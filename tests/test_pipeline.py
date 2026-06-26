from __future__ import annotations

from pathlib import Path

import pytest

from vibecaptioner.pipeline import CaptionPipeline, PipelineConfig
from vibecaptioner.schema import ClipMetadata

from .conftest import FakeBackend, read_json, scene_payload, verification_payload


def test_pipeline_verification_escalates_when_score_is_low(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_text("fake", encoding="utf-8")
    output = tmp_path / "out"

    patch_media(monkeypatch, clip)
    backend = FakeBackend(
        [
            scene_payload(),
            scene_payload(),
            verification_payload(0.4, "needs_escalation"),
            scene_payload(),
            verification_payload(0.9, "verified"),
        ],
        ["A person walks through a simple room."],
    )
    result = CaptionPipeline(
        backend,
        PipelineConfig(clips_dir=tmp_path, output_dir=output, verify_threshold=0.75),
    ).run()

    assert result.succeeded == 1
    assert backend.media_labels == ["draft", "motion", "motion", "escalate", "escalate"]
    assert (output / "clip.scene.json").exists()
    assert read_json(output / "dataset.json")[0]["caption"] == "A person walks through a simple room."


def test_pipeline_marks_clip_not_captionable_after_failed_escalation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_text("fake", encoding="utf-8")
    output = tmp_path / "out"

    patch_media(monkeypatch, clip)
    backend = FakeBackend(
        [
            scene_payload(),
            scene_payload(),
            verification_payload(0.4, "needs_escalation"),
            scene_payload(),
            verification_payload(0.5, "not_captionable"),
        ]
    )
    result = CaptionPipeline(
        backend,
        PipelineConfig(clips_dir=tmp_path, output_dir=output, verify_threshold=0.75),
    ).run()

    assert result.failed == 1
    assert read_json(output / "dataset.json") == []
    failures = (output / "failures.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(failures) == 1
    assert "below threshold" in failures[0]


def test_pipeline_retries_invalid_json_response(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_text("fake", encoding="utf-8")
    output = tmp_path / "out"

    patch_media(monkeypatch, clip)
    backend = FakeBackend(
        [
            {"metadata": scene_payload()["metadata"], "subjects": [{"id": "bad", "confidence": 3}]},
            scene_payload(),
            scene_payload(),
            verification_payload(0.9, "verified"),
        ],
        ["A clean final caption."],
    )

    result = CaptionPipeline(
        backend,
        PipelineConfig(clips_dir=tmp_path, output_dir=output, json_retries=1),
    ).run()

    assert result.succeeded == 1
    assert len(backend.json_prompts) == 4
    assert "previous response could not be parsed or validated" in backend.json_prompts[1].lower()


def test_pipeline_skips_existing_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_text("fake", encoding="utf-8")
    output = tmp_path / "out"
    output.mkdir()
    (output / "clip.scene.json").write_text("{}", encoding="utf-8")
    (output / "clip.txt").write_text("Existing caption.\n", encoding="utf-8")

    patch_media(monkeypatch, clip)
    backend = FakeBackend([])
    result = CaptionPipeline(backend, PipelineConfig(clips_dir=tmp_path, output_dir=output)).run()

    assert result.skipped == 1
    assert read_json(output / "dataset.json")[0]["caption"] == "Existing caption."


def patch_media(monkeypatch: pytest.MonkeyPatch, expected_clip: Path) -> None:
    from vibecaptioner import pipeline

    def fake_probe(path: Path) -> ClipMetadata:
        assert path == expected_clip
        return ClipMetadata(
            filename=path.name,
            path=str(path),
            duration_seconds=1.0,
            width=320,
            height=240,
            fps=24,
        )

    def fake_render(path: Path, cache_dir: Path, spec):
        from vibecaptioner.media import MediaView

        assert path == expected_clip
        video_path = cache_dir / f"{spec.label}.mp4"
        frame_path = cache_dir / f"{spec.label}.jpg"
        video_path.parent.mkdir(parents=True, exist_ok=True)
        video_path.write_text("video", encoding="utf-8")
        frame_path.write_text("frame", encoding="utf-8")
        return MediaView(
            label=spec.label,
            video_path=video_path,
            frame_paths=(frame_path,),
            fps=spec.fps,
            max_edge=spec.max_edge,
            size=spec.size,
        )

    monkeypatch.setattr(pipeline, "probe_video", fake_probe)
    monkeypatch.setattr(pipeline, "render_media_view", fake_render)

