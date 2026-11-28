"""An MCP server exposing a notes store, a calculator and sandboxed file search.

Built on the official ``mcp`` Python SDK (``MCPServer``). Every file operation is
confined to a single root directory, and notes are persisted as JSON inside it.

Run it over stdio (what Claude Desktop / Claude Code expect)::

    agent-forge mcp serve --root ~/agent-forge-sandbox
    # or: python -m agent_forge.mcp.server --root ~/agent-forge-sandbox
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field

from agent_forge.memory.vector import VectorMemory
from agent_forge.tools.builtins import safe_eval

NOTES_FILE = ".agent-forge-notes.json"
DEFAULT_ROOT = Path.home() / ".agent-forge" / "sandbox"
MAX_READ_CHARS = 50_000

INSTRUCTIONS = """Tools for an agent's workspace: a persistent notes store (add, list, \
search, delete), an exact calculator, and read-only search over files in a sandboxed \
directory. Paths are always relative to the sandbox root."""


class Note(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    title: str
    body: str
    tags: list[str] = Field(default_factory=list)
    created_at: float = Field(default_factory=time.time)


class NotesStore:
    """JSON-file-backed notes with similarity search via the local hashing embedder."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.notes: dict[str, Note] = {}
        if path.exists():
            for raw in json.loads(path.read_text(encoding="utf-8")):
                note = Note.model_validate(raw)
                self.notes[note.id] = note

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = [n.model_dump() for n in self.notes.values()]
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def add(self, title: str, body: str, tags: list[str]) -> Note:
        with self._lock:
            note = Note(title=title, body=body, tags=sorted({t.lower() for t in tags}))
            self.notes[note.id] = note
            self._save()
            return note

    def delete(self, note_id: str) -> bool:
        with self._lock:
            if self.notes.pop(note_id, None) is None:
                return False
            self._save()
            return True

    def search(self, query: str, limit: int) -> list[tuple[Note, float]]:
        index = VectorMemory()
        for note in self.notes.values():
            index.add(f"{note.title}\n{note.body}\n{' '.join(note.tags)}", note_id=note.id)
        return [
            (self.notes[h.record.metadata["note_id"]], h.score)
            for h in index.search(query, k=limit)
        ]


def resolve_in_root(root: Path, relative: str) -> Path:
    """Resolve ``relative`` inside ``root``, rejecting traversal and symlink escapes."""
    candidate = (root / relative).resolve()
    if candidate != root and root not in candidate.parents:
        raise ToolError(f"path {relative!r} is outside the sandbox root")
    return candidate


def build_server(root: str | Path) -> MCPServer:
    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    notes = NotesStore(root / NOTES_FILE)
    server = MCPServer("agent-forge", instructions=INSTRUCTIONS, log_level="WARNING")

    @server.tool()
    def add_note(title: str, body: str, tags: list[str] | None = None) -> dict[str, Any]:
        """Save a note to the persistent notes store and return it (with its id)."""
        if not title.strip():
            raise ToolError("title must not be empty")
        return notes.add(title.strip(), body, tags or []).model_dump()

    @server.tool()
    def list_notes(tag: str | None = None) -> list[dict[str, Any]]:
        """List saved notes, newest first, optionally only those with a given tag."""
        items = sorted(notes.notes.values(), key=lambda n: n.created_at, reverse=True)
        if tag:
            items = [n for n in items if tag.lower() in n.tags]
        return [n.model_dump() for n in items]

    @server.tool()
    def search_notes(query: str, limit: int = 5) -> list[dict[str, Any]]:
        """Find the notes most similar to a query (lexical similarity)."""
        return [{**n.model_dump(), "score": s} for n, s in notes.search(query, max(1, limit))]

    @server.tool()
    def delete_note(note_id: str) -> str:
        """Delete a note by id."""
        if not notes.delete(note_id):
            raise ToolError(f"no note with id {note_id!r}")
        return f"Deleted note {note_id}."

    @server.tool()
    def calculate(expression: str) -> float:
        """Evaluate an arithmetic expression exactly, e.g. "2 ** 10 / sqrt(16)"."""
        try:
            return float(safe_eval(expression))
        except (ValueError, ZeroDivisionError, OverflowError) as exc:
            raise ToolError(str(exc)) from exc

    @server.tool()
    def search_files(
        pattern: str = "*", contains: str | None = None, limit: int = 20
    ) -> list[dict[str, Any]]:
        """Find files in the sandbox by glob pattern (e.g. "*.md") and optional text.

        Returns relative paths, sizes and, when `contains` is given, the first matching line.
        """
        results: list[dict[str, Any]] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            for filename in sorted(filenames):
                if filename == NOTES_FILE or not fnmatch.fnmatch(filename, pattern):
                    continue
                path = Path(dirpath) / filename
                # os.walk lists file symlinks; skip any whose target escapes the root.
                resolved = path.resolve()
                if root not in resolved.parents or not resolved.is_file():
                    continue
                entry: dict[str, Any] = {
                    "path": str(path.relative_to(root)),
                    "bytes": resolved.stat().st_size,
                }
                if contains:
                    try:
                        text = path.read_text(encoding="utf-8")
                    except (UnicodeDecodeError, OSError):
                        continue
                    match = next(
                        (
                            (n, line.strip())
                            for n, line in enumerate(text.splitlines(), 1)
                            if contains.lower() in line.lower()
                        ),
                        None,
                    )
                    if match is None:
                        continue
                    entry["line"], entry["match"] = match
                results.append(entry)
                if len(results) >= limit:
                    return results
        return results

    @server.tool()
    def read_file(path: str, max_chars: int = 20_000) -> str:
        """Read a UTF-8 text file from the sandbox (path relative to the sandbox root)."""
        target = resolve_in_root(root, path)
        if not target.is_file():
            raise ToolError(f"{path!r} is not a file")
        try:
            text = target.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ToolError(f"{path!r} is not a UTF-8 text file") from exc
        limit = min(max_chars, MAX_READ_CHARS)
        return text if len(text) <= limit else text[:limit] + "\n... [truncated]"

    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="agent-forge MCP server (stdio)")
    parser.add_argument(
        "--root",
        default=os.getenv("AGENT_FORGE_MCP_ROOT", str(DEFAULT_ROOT)),
        help="sandbox directory for files and notes (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    build_server(args.root).run("stdio")


if __name__ == "__main__":
    main()
