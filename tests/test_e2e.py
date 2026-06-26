from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from vibecaptioner.pipeline import CaptionPipeline, PipelineConfig

from .conftest import FakeBackend, read_json, scene_payload, verification_payload


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe is not installed")
def test_e2e_with_synthetic_mp4_and_mocked_vlm(tmp_path: Path) -> None:
    clip_dir = tmp_path / "clips"
    clip_dir.mkdir()
    clip = clip_dir / "synthetic.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=160x120:rate=12:duration=1",
            "-pix_fmt",
            "yuv420p",
            str(clip),
        ],
        check=True,
    )

    backend = FakeBackend(
        [
            scene_payload(),
            scene_payload(),
            verification_payload(0.95, "verified"),
        ],
        ["A colorful test pattern fills the frame in a static synthetic video clip."],
    )
    output = tmp_path / "captions"
    result = CaptionPipeline(
        backend,
        PipelineConfig(
            clips_dir=clip_dir,
            output_dir=output,
            max_frames=8,
            draft_max_edge=160,
            motion_size=64,
        ),
    ).run()

    assert result.succeeded == 1
    assert (output / "synthetic.scene.json").exists()
    assert (output / "synthetic.txt").exists()
    dataset = read_json(output / "dataset.json")
    assert dataset[0]["video"] == str(clip.resolve())
    assert "colorful test pattern" in dataset[0]["caption"]
    assert (output / "failures.jsonl").read_text(encoding="utf-8") == ""

