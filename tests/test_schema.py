from __future__ import annotations

import pytest
from pydantic import ValidationError

from vibecaptioner.schema import SceneDescription

from .conftest import scene_payload


def test_scene_schema_accepts_balanced_payload() -> None:
    scene = SceneDescription.model_validate(scene_payload())
    assert scene.subjects[0].id == "subject_1"
    assert scene.environment.setting == "indoor room"
    assert scene.anime.holds == ["brief hold on the standing pose"]


def test_scene_schema_accepts_anime_terminology_payload() -> None:
    payload = scene_payload()
    payload["anime"] = {
        "animation_style": "hand-drawn anime action cut",
        "techniques": ["sakuga burst", "limited animation"],
        "smears": ["a single-frame arm smear during the swing"],
        "holds": ["held anticipation pose before the strike"],
        "mouth_flaps": ["two-frame mouth flap while the character speaks"],
        "impact_frames": ["high-contrast impact frame at contact"],
        "speed_lines": ["diagonal speed lines behind the subject"],
        "effects_animation": ["dust puffs animated on impact"],
        "limited_animation": ["background remains held while the character moves"],
        "compositing_or_camera_tricks": ["quick camera shake on impact"],
        "timing_notes": "Fast anticipation, one impact frame, then a short hold.",
        "confidence": 0.9,
    }

    scene = SceneDescription.model_validate(payload)

    assert scene.anime.smears == ["a single-frame arm smear during the swing"]
    assert scene.anime.mouth_flaps == ["two-frame mouth flap while the character speaks"]


def test_scene_schema_rejects_out_of_range_confidence() -> None:
    payload = scene_payload()
    payload["subjects"][0]["confidence"] = 1.5
    with pytest.raises(ValidationError):
        SceneDescription.model_validate(payload)
