from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from vibecaptioner.backends import VLMBackend
from vibecaptioner.media import MediaView


class FakeBackend(VLMBackend):
    def __init__(self, json_responses: list[dict[str, Any]], text_responses: list[str] | None = None):
        self.json_responses = list(json_responses)
        self.text_responses = list(text_responses or ["A clean final caption."])
        self.json_prompts: list[str] = []
        self.text_prompts: list[str] = []
        self.media_labels: list[str | None] = []

    def generate_json(
        self,
        prompt: str,
        media: MediaView | None,
        schema: dict[str, Any],
        *,
        temperature: float = 0,
    ) -> dict[str, Any]:
        self.json_prompts.append(prompt)
        self.media_labels.append(media.label if media else None)
        if not self.json_responses:
            raise AssertionError("no fake JSON responses left")
        return self.json_responses.pop(0)

    def generate_text(
        self,
        prompt: str,
        media: MediaView | None = None,
        *,
        temperature: float = 0.2,
    ) -> str:
        self.text_prompts.append(prompt)
        if not self.text_responses:
            raise AssertionError("no fake text responses left")
        return self.text_responses.pop(0)

    def warmup(self) -> None:
        return None


def scene_payload(score: float = 0.9, status: str = "unverified") -> dict[str, Any]:
    return {
        "metadata": metadata_payload(),
        "subjects": [
            {
                "id": "subject_1",
                "role": "person",
                "name": None,
                "visual_description": "A person near the center of the frame.",
                "clothing_or_appearance": "Dark top.",
                "actions": ["walks forward"],
                "confidence": 0.8,
            }
        ],
        "objects": [
            {
                "id": "object_1",
                "name": "table",
                "description": "A small table.",
                "location": "foreground",
                "relevance": "near the subject",
                "confidence": 0.7,
            }
        ],
        "environment": {
            "setting": "indoor room",
            "lighting": "even light",
            "weather_or_time_cues": "",
            "background": "plain background",
            "mood": "neutral",
        },
        "camera": {
            "framing": "medium shot",
            "angle": "eye level",
            "movement": "static",
            "focus": "subject",
            "composition": "centered",
        },
        "anime": {
            "animation_style": "simple anime-style character animation",
            "techniques": ["held pose"],
            "smears": [],
            "holds": ["brief hold on the standing pose"],
            "mouth_flaps": [],
            "impact_frames": [],
            "speed_lines": [],
            "effects_animation": [],
            "limited_animation": ["minimal body motion between poses"],
            "compositing_or_camera_tricks": [],
            "timing_notes": "The motion reads as simple limited animation.",
            "confidence": 0.7,
        },
        "timeline": [
            {
                "start_seconds": 0,
                "end_seconds": 1,
                "participants": ["subject_1"],
                "action": "The person walks forward.",
                "confidence": 0.8,
            }
        ],
        "audio": {
            "speech": "",
            "music": "",
            "ambient": "",
            "notable_sounds": [],
            "confidence": 0,
        },
        "uncertainties": [],
        "verification": verification_payload(score, status),
    }


def verification_payload(score: float = 0.9, status: str = "verified") -> dict[str, Any]:
    return {
        "score": score,
        "issues": [],
        "missing_evidence": [],
        "hallucinations": [],
        "recommendations": [],
        "final_status": status,
    }


def metadata_payload() -> dict[str, Any]:
    return {
        "filename": "clip.mp4",
        "path": "/tmp/clip.mp4",
        "duration_seconds": 1.0,
        "width": 320,
        "height": 240,
        "fps": 24.0,
    }


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
