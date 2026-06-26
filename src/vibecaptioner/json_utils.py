from __future__ import annotations

import json
import re
from typing import Any


class JsonExtractionError(ValueError):
    pass


def extract_json_text(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        raise JsonExtractionError("response was empty")

    if _loads(stripped) is not None:
        return stripped

    fenced = re.findall(r"```(?:json)?\s*(.*?)```", stripped, flags=re.DOTALL | re.IGNORECASE)
    for candidate in fenced:
        candidate = candidate.strip()
        if _loads(candidate) is not None:
            return candidate

    balanced = _first_balanced_json_object(stripped)
    if balanced and _loads(balanced) is not None:
        return balanced

    raise JsonExtractionError("could not find a valid JSON object in model response")


def parse_json_object(text: str) -> dict[str, Any]:
    json_text = extract_json_text(text)
    value = json.loads(json_text)
    if not isinstance(value, dict):
        raise JsonExtractionError("expected a JSON object")
    return value


def _loads(text: str) -> Any | None:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _first_balanced_json_object(text: str) -> str | None:
    start = text.find("{")
    if start < 0:
        return None

    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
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

