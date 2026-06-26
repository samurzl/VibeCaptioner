from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from vibecaptioner import cli
from vibecaptioner.motion_filter import (
    MotionPreviewConfig,
    MotionPreviewRunner,
    MotionPruneConfig,
    MotionPruneRunner,
    MotionScore,
    classify_motion_strength,
)


class StaticMotionExtractor:
    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores

    def extract_many(self, clips: list[Path]) -> list[MotionScore]:
        return [
            MotionScore(
                path=clip.resolve(),
                motion_strength=self.scores[clip.name],
                summary={
                    "motion_strength": self.scores[clip.name],
                    "motion_mean": self.scores[clip.name] / 2,
                    "motion_p90": self.scores[clip.name],
                    "motion_p99": self.scores[clip.name] * 1.1,
                    "motion_active_ratio": 0.5,
                    "still_ratio": 0.0,
                    "sampled_frames": 8,
                },
            )
            for clip in clips
        ]


def write_clip(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("fake video", encoding="utf-8")
    return path


def test_motion_classification_keeps_exact_thresholds() -> None:
    assert (
        classify_motion_strength(1.0, low_threshold=1.0, high_threshold=2.0).decision
        == "keep"
    )
    assert (
        classify_motion_strength(2.0, low_threshold=1.0, high_threshold=2.0).decision
        == "keep"
    )
    assert (
        classify_motion_strength(0.99, low_threshold=1.0, high_threshold=2.0).reason
        == "too_still"
    )
    assert (
        classify_motion_strength(2.01, low_threshold=1.0, high_threshold=2.0).reason
        == "too_much_motion"
    )


def test_motion_filter_config_requires_a_threshold(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one"):
        MotionPreviewConfig(clips_dir=tmp_path)


def test_preview_copies_examples_without_touching_sources(tmp_path: Path) -> None:
    clips_dir = tmp_path / "clips"
    clips = [
        write_clip(clips_dir / "still_extreme.mp4"),
        write_clip(clips_dir / "still_near.mp4"),
        write_clip(clips_dir / "keep_low.mp4"),
        write_clip(clips_dir / "keep_high.mp4"),
        write_clip(clips_dir / "chaotic.mp4"),
    ]
    extractor = StaticMotionExtractor(
        {
            "still_extreme.mp4": 0.1,
            "still_near.mp4": 0.29,
            "keep_low.mp4": 0.3,
            "keep_high.mp4": 8.0,
            "chaotic.mp4": 9.0,
        }
    )

    result = MotionPreviewRunner(
        MotionPreviewConfig(
            clips_dir=clips_dir,
            low_threshold=0.3,
            high_threshold=8.0,
            output_dir=tmp_path / "preview",
            examples_per_group=10,
        ),
        extractor=extractor,
    ).run()

    assert result.total == 5
    assert result.rejected == 3
    assert result.kept == 2
    assert all(clip.exists() for clip in clips)
    assert (result.output_dir / "too_still" / "still_extreme.mp4").exists()
    assert (result.output_dir / "too_much_motion" / "chaotic.mp4").exists()
    assert (result.output_dir / "borderline_low_kept" / "keep_low.mp4").exists()
    assert (result.output_dir / "borderline_high_kept" / "keep_high.mp4").exists()

    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["summary"]["rejected"] == 3
    assert manifest["summary"]["copied"] == result.copied
    assert len(manifest["entries"]) == 5
    chaotic = next(entry for entry in manifest["entries"] if entry["path"].endswith("chaotic.mp4"))
    assert chaotic["decision"] == "reject"
    assert chaotic["reason"] == "too_much_motion"
    assert chaotic["destination_paths"]

    with result.scores_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 5
    assert {row["reason"] for row in rows} == {
        "too_still",
        "too_much_motion",
        "within_thresholds",
    }


def test_prune_moves_rejected_clips_preserving_paths_and_collisions(tmp_path: Path) -> None:
    clips_dir = tmp_path / "clips"
    keep = write_clip(clips_dir / "keep.mp4")
    low = write_clip(clips_dir / "reject.mp4")
    high = write_clip(clips_dir / "nested" / "high.mp4")
    rejected_dir = tmp_path / "rejected"
    existing = write_clip(rejected_dir / "reject.mp4")
    extractor = StaticMotionExtractor(
        {
            "keep.mp4": 1.0,
            "reject.mp4": 0.1,
            "high.mp4": 9.0,
        }
    )

    result = MotionPruneRunner(
        MotionPruneConfig(
            clips_dir=clips_dir,
            low_threshold=0.3,
            high_threshold=8.0,
            recursive=True,
            rejected_dir=rejected_dir,
        ),
        extractor=extractor,
    ).run()

    assert result.rejected == 2
    assert result.moved == 2
    assert keep.exists()
    assert not low.exists()
    assert not high.exists()
    assert existing.exists()
    assert (rejected_dir / "reject.1.mp4").exists()
    assert (rejected_dir / "nested" / "high.mp4").exists()

    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    moved = [entry for entry in manifest["entries"] if entry["decision"] == "reject"]
    assert len(moved) == 2
    assert all(entry["destination_paths"] for entry in moved)

    with result.scores_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3
    assert sum(1 for row in rows if row["decision"] == "reject") == 2


def test_motion_filter_cli_parses_preview_and_prune_defaults(tmp_path: Path) -> None:
    parser = cli.build_parser()

    preview = parser.parse_args(
        [
            "preview-motion-filter",
            str(tmp_path),
            "--low-threshold",
            "0.3",
            "--high-threshold",
            "8.0",
        ]
    )
    assert preview.low_threshold == 0.3
    assert preview.high_threshold == 8.0
    assert preview.examples_per_group == 24
    assert preview.sample_frames == 8
    assert preview.func is cli.run_preview_motion_filter

    prune = parser.parse_args(
        [
            "prune-motion-filter",
            str(tmp_path),
            "--low-threshold",
            "0.3",
            "--high-threshold",
            "8.0",
        ]
    )
    assert prune.low_threshold == 0.3
    assert prune.high_threshold == 8.0
    assert prune.sample_frames == 8
    assert prune.func is cli.run_prune_motion_filter
