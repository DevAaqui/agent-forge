"""Getting structured data out of free-form model text.

Planner, critic and router prompts ask for JSON. Models usually comply, but may wrap it
in a Markdown fence or add a sentence around it. :func:`parse_json_model` finds the first
JSON object in the text and validates it against a Pydantic model, so callers get either
a typed object or ``None`` (and can fall back), never a crash.

Provider-native structured outputs would be stricter; this keeps the patterns portable
across every provider, including small local models.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, ValidationError

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(text: str) -> Any | None:
    """Return the first JSON object/array found in ``text``, or ``None``."""
    candidates = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    decoder = json.JSONDecoder()
    for candidate in candidates:
        for start, char in enumerate(candidate):
            if char not in "{[":
                continue
            try:
                value, _ = decoder.raw_decode(candidate[start:])
            except json.JSONDecodeError:
                continue
            return value
    return None


def parse_json_model[M: BaseModel](text: str, model: type[M]) -> M | None:
    """Extract JSON from ``text`` and validate it as ``model``; ``None`` on failure."""
    data = extract_json(text)
    if data is None:
        return None
    try:
        return model.model_validate(data)
    except ValidationError:
        return None
