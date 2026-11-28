"""Run model-written Python in a constrained subprocess.

.. warning::

   **This is not a security boundary.** It limits accidents, not attackers. The child
   process runs as your user, can read any file you can read, and can open network
   connections. For untrusted code use a real isolation layer: a container with no
   network and a read-only filesystem, gVisor, Firecracker, or a hosted sandbox.

What it does do:

* runs ``python -I`` (isolated mode: ignores ``PYTHON*`` env vars and user site-packages)
  in a fresh temporary working directory that is deleted afterwards;
* passes a minimal environment (no API keys or other secrets from your shell);
* enforces a wall-clock timeout and kills the whole process group on expiry;
* on POSIX, sets ``RLIMIT_CPU``, ``RLIMIT_FSIZE``, ``RLIMIT_NOFILE`` and, where the OS
  honours it (Linux), ``RLIMIT_AS`` for memory;
* truncates captured stdout/stderr.
"""

from __future__ import annotations

import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from agent_forge.tools.base import FunctionTool

# Runs inside the child before user code: apply resource limits, then exec the script.
_BOOTSTRAP = """
import runpy, sys
try:
    import resource
except ImportError:  # Windows
    resource = None

def _limit(name, value):
    if resource is None or not hasattr(resource, name):
        return
    kind = getattr(resource, name)
    soft, hard = resource.getrlimit(kind)
    if hard != resource.RLIM_INFINITY:
        value = min(value, hard)
    try:
        resource.setrlimit(kind, (value, hard))
    except (ValueError, OSError):
        pass  # e.g. macOS does not enforce RLIMIT_AS

cpu_s, mem_bytes, fsize_bytes = (int(x) for x in sys.argv[1:4])
_limit("RLIMIT_CPU", cpu_s)
_limit("RLIMIT_AS", mem_bytes)
_limit("RLIMIT_FSIZE", fsize_bytes)
_limit("RLIMIT_NOFILE", 64)
script = sys.argv[4]
sys.argv = [script]
runpy.run_path(script, run_name="__main__")
"""


@dataclass
class ExecutionResult:
    stdout: str
    stderr: str
    exit_code: int | None
    timed_out: bool
    duration_s: float

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    def to_text(self) -> str:
        parts = []
        if self.timed_out:
            parts.append(f"[timed out after {self.duration_s:.1f}s]")
        else:
            parts.append(f"[exit code {self.exit_code}]")
        if self.stdout:
            parts.append(f"stdout:\n{self.stdout}")
        if self.stderr:
            parts.append(f"stderr:\n{self.stderr}")
        if not self.stdout and not self.stderr:
            parts.append("(no output - use print() to show results)")
        return "\n".join(parts)


def _clip(text: str, limit: int) -> str:
    return (
        text
        if len(text) <= limit
        else text[:limit] + f"\n... [truncated {len(text) - limit} chars]"
    )


def run_python(
    code: str,
    *,
    timeout_s: float = 10.0,
    memory_mb: int = 512,
    max_file_mb: int = 10,
    max_output_chars: int = 10_000,
    python: str = sys.executable,
) -> ExecutionResult:
    """Execute ``code`` in a subprocess with a timeout and resource limits."""
    with tempfile.TemporaryDirectory(prefix="agent-forge-sandbox-") as workdir:
        script = Path(workdir) / "main.py"
        script.write_text(code, encoding="utf-8")
        env = {
            "PATH": os.defpath,
            "HOME": workdir,
            "TMPDIR": workdir,
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        cmd = [
            python,
            "-I",
            "-c",
            _BOOTSTRAP,
            str(math.ceil(timeout_s) + 1),
            str(memory_mb * 1024 * 1024),
            str(max_file_mb * 1024 * 1024),
            str(script),
        ]
        start = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            cwd=workdir,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=os.name == "posix",  # own process group, so we can kill children
        )
        timed_out = False
        try:
            stdout, stderr = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL)
            else:  # pragma: no cover
                proc.kill()
            stdout, stderr = proc.communicate()
        return ExecutionResult(
            stdout=_clip(stdout, max_output_chars),
            stderr=_clip(stderr, max_output_chars),
            exit_code=None if timed_out else proc.returncode,
            timed_out=timed_out,
            duration_s=time.perf_counter() - start,
        )


def make_python_tool(
    *, timeout_s: float = 10.0, memory_mb: int = 512, requires_approval: bool = True
) -> FunctionTool:
    """A ``run_python`` tool. Approval is required by default, since it runs code."""

    def run_python_code(code: str) -> str:
        """Execute a self-contained Python 3 script and return its stdout/stderr.

        State does not persist between calls. Print anything you want to see.

        Args:
            code: The complete Python source to run.
        """
        return run_python(code, timeout_s=timeout_s, memory_mb=memory_mb).to_text()

    return FunctionTool(run_python_code, name="run_python", requires_approval=requires_approval)
