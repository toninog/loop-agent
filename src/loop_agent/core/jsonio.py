"""Robust JSON-object extraction from possibly-messy LLM output."""

from __future__ import annotations

import json
from typing import Any


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first well-formed JSON object from ``text``.

    Handles fenced code blocks (```json ... ```), leading/trailing prose, and
    returns ``None`` when no parseable object is found. Never raises.
    """
    if not text:
        return None

    candidate = _strip_code_fences(text.strip())

    # Fast path: the whole thing is a JSON object.
    parsed = _try_load(candidate)
    if parsed is not None:
        return parsed

    # Otherwise, scan for the first balanced {...} region and try to parse it.
    for start in _object_starts(candidate):
        region = _balanced_object(candidate, start)
        if region is None:
            continue
        parsed = _try_load(region)
        if parsed is not None:
            return parsed
    return None


def _strip_code_fences(text: str) -> str:
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    # Drop the opening fence (``` or ```json) and a matching closing fence.
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _try_load(text: str) -> dict[str, Any] | None:
    try:
        value = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _object_starts(text: str) -> list[int]:
    return [index for index, char in enumerate(text) if char == "{"]


def _balanced_object(text: str, start: int) -> str | None:
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None
