from __future__ import annotations

import pytest
from pydantic import ValidationError

from vibecaptioner.schema import SceneDescription

from .conftest import scene_payload


def test_scene_schema_accepts_balanced_payload() -> None:
    scene = SceneDescription.model_validate(scene_payload())
    assert scene.subjects[0].id == "subject_1"
    assert scene.environment.setting == "indoor room"


def test_scene_schema_rejects_out_of_range_confidence() -> None:
    payload = scene_payload()
    payload["subjects"][0]["confidence"] = 1.5
    with pytest.raises(ValidationError):
        SceneDescription.model_validate(payload)

