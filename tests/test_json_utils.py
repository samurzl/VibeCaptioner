from __future__ import annotations

import pytest

from vibecaptioner.json_utils import JsonExtractionError, parse_json_object


def test_parse_json_object_from_fenced_response() -> None:
    assert parse_json_object('Here:\n```json\n{"ok": true}\n```') == {"ok": True}


def test_parse_json_object_from_surrounding_text() -> None:
    assert parse_json_object('prefix {"value": {"nested": 3}} suffix') == {
        "value": {"nested": 3}
    }


def test_parse_json_object_rejects_missing_json() -> None:
    with pytest.raises(JsonExtractionError):
        parse_json_object("no structured data")

