from __future__ import annotations

import builtins
import json
from pathlib import Path

import pytest

from vibecaptioner import cli
from vibecaptioner import dedupe
from vibecaptioner.dedupe import (
    ClipFeatureExtractor,
    ClipFeatures,
    DedupeConfig,
    DedupeDependencyError,
    DedupeRunner,
    assign_motion_bins,
    find_metadata_duplicates,
    motion_bin_quotas,
    select_diverse_clips,
    target_keep_count,
    weighted_similarity,
)


def feature(
    path: Path,
    *,
    semantic: tuple[float, ...] = (1.0, 0.0),
    tags: tuple[float, ...] = (1.0, 0.0),
    motion: tuple[float, ...] = (1.0, 0.0),
    style: tuple[float, ...] = (1.0, 0.0),
    motion_strength: float = 1.0,
    quality_score: float = 1.0,
    frame_count: int | None = None,
) -> ClipFeatures:
    summary = {"quality_score": quality_score, "motion_strength": motion_strength}
    if frame_count is not None:
        summary["frame_count"] = frame_count
    return ClipFeatures(
        path=path.resolve(),
        semantic=semantic,
        tags=tags,
        motion=motion,
        style=style,
        motion_strength=motion_strength,
        quality_score=quality_score,
        summary=summary,
    )


class StaticExtractor:
    def __init__(self, features: dict[str, ClipFeatures]) -> None:
        self.features = features

    def extract(self, clip: Path) -> ClipFeatures:
        return self.features[clip.name]


class BatchExtractor(StaticExtractor):
    def __init__(self, features: dict[str, ClipFeatures]) -> None:
        super().__init__(features)
        self.extract_calls = 0
        self.extract_many_calls = 0

    def extract(self, clip: Path) -> ClipFeatures:
        self.extract_calls += 1
        return super().extract(clip)

    def extract_many(self, clips: list[Path]) -> list[ClipFeatures]:
        self.extract_many_calls += 1
        return [self.features[clip.name] for clip in clips]


def test_target_keep_count_validates_ratio() -> None:
    assert target_keep_count(10, 0.7) == 7
    assert target_keep_count(3, 0.01) == 1
    assert target_keep_count(0, 0.7) == 0

    with pytest.raises(ValueError, match="keep_ratio"):
        target_keep_count(10, 0)
    with pytest.raises(ValueError, match="keep_ratio"):
        DedupeConfig(clips_dir=Path("clips"), keep_ratio=1.5)
    with pytest.raises(ValueError, match="model_batch_size"):
        DedupeConfig(clips_dir=Path("clips"), model_batch_size=0)


def test_motion_bin_quotas_use_sqrt_smoothing() -> None:
    assert motion_bin_quotas({0: 1, 1: 9}, target=5) == {0: 1, 1: 4}
    assert motion_bin_quotas({0: 2, 1: 2, 2: 2, 3: 2, 4: 2}, target=5) == {
        0: 1,
        1: 1,
        2: 1,
        3: 1,
        4: 1,
    }


def test_weighted_similarity_uses_all_feature_groups(tmp_path: Path) -> None:
    left = feature(tmp_path / "left.mp4")
    same = feature(tmp_path / "same.mp4")
    different = feature(
        tmp_path / "different.mp4",
        semantic=(0.0, 1.0),
        tags=(0.0, 1.0),
        motion=(0.0, 1.0),
        style=(0.0, 1.0),
        motion_strength=20.0,
    )

    assert weighted_similarity(left, same).total == pytest.approx(1.0)
    assert weighted_similarity(left, different).total < 0.1


def test_select_diverse_clips_balances_motion_bins(tmp_path: Path) -> None:
    features = [
        feature(
            tmp_path / f"clip_{index}.mp4",
            semantic=(1.0 if index % 2 == 0 else 0.0, 1.0 if index % 2 else 0.0),
            motion_strength=float(index),
            quality_score=1.0,
        )
        for index in range(10)
    ]

    selected = select_diverse_clips(features, 5, seed=123)
    bins = assign_motion_bins(features)

    assert len(selected) == 5
    assert {bins[path] for path in selected} == {0, 1, 2, 3, 4}


def test_select_diverse_clips_weakly_balances_frame_counts(tmp_path: Path) -> None:
    features = []
    for motion_bin in range(5):
        features.extend(
            [
                feature(
                    tmp_path / f"bin_{motion_bin}_short.mp4",
                    motion_strength=float(motion_bin * 2),
                    quality_score=1.0,
                    frame_count=9,
                ),
                feature(
                    tmp_path / f"bin_{motion_bin}_long.mp4",
                    motion_strength=float((motion_bin * 2) + 1),
                    quality_score=0.5,
                    frame_count=81,
                ),
            ]
        )
    features_by_path = {item.path.resolve(): item for item in features}

    selected = select_diverse_clips(features, 5, seed=123)
    selected_frame_counts = [features_by_path[path].summary["frame_count"] for path in selected]

    assert len(selected) == 5
    assert selected_frame_counts.count(9) == 3
    assert selected_frame_counts.count(81) == 2


def test_metadata_overlap_chooses_quality_representative(tmp_path: Path) -> None:
    clip_a = (tmp_path / "a.mp4").resolve()
    clip_b = (tmp_path / "b.mp4").resolve()
    clip_c = (tmp_path / "c.mp4").resolve()
    features = {
        clip_a: feature(clip_a, quality_score=0.4),
        clip_b: feature(clip_b, quality_score=0.9),
        clip_c: feature(clip_c, quality_score=0.8),
    }
    metadata = {
        clip_a: {"post_id": 10, "clip_start_frame": 0, "clip_end_frame": 81},
        clip_b: {"post_id": 10, "clip_start_frame": 20, "clip_end_frame": 101},
        clip_c: {"post_id": 10, "clip_start_frame": 200, "clip_end_frame": 281},
    }

    duplicates = find_metadata_duplicates(features, metadata)

    assert len(duplicates) == 1
    assert duplicates[0].duplicate == clip_a
    assert duplicates[0].representative == clip_b
    assert duplicates[0].overlap_ratio > 0.5


def test_dedupe_cli_parses_defaults(tmp_path: Path) -> None:
    parser = cli.build_parser()

    args = parser.parse_args(["dedupe-clips", str(tmp_path)])

    assert args.keep_ratio == 0.7
    assert args.sample_frames == 8
    assert args.model_batch_size == 32
    assert args.device == "auto"
    assert args.func is cli.run_dedupe_clips


def test_runner_uses_batch_feature_extraction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dedupe, "require_ffmpeg", lambda: None)
    clips = [tmp_path / f"clip_{index}.mp4" for index in range(3)]
    for clip in clips:
        clip.write_text("fake", encoding="utf-8")
    extractor = BatchExtractor(
        {clip.name: feature(clip, motion_strength=float(index)) for index, clip in enumerate(clips)}
    )

    DedupeRunner(
        DedupeConfig(clips_dir=tmp_path, keep_ratio=1.0),
        extractor=extractor,
    ).run()

    assert extractor.extract_many_calls == 1
    assert extractor.extract_calls == 0


def test_runner_reports_progress_and_quiet_suppresses_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(dedupe, "require_ffmpeg", lambda: None)
    clip = tmp_path / "clip.mp4"
    clip.write_text("fake", encoding="utf-8")
    extractor = StaticExtractor({clip.name: feature(clip)})

    DedupeRunner(
        DedupeConfig(clips_dir=tmp_path, dry_run=True),
        extractor=extractor,
    ).run()

    output = capsys.readouterr().out
    assert "dedupe: starting dry run" in output
    assert "dedupe: found 1 clip" in output
    assert "dry run: files will not be moved" in output
    assert "dedupe: extracting clip features" in output
    assert "dedupe: selection progress [1/1]" in output
    assert "dedupe: writing manifest" in output

    DedupeRunner(
        DedupeConfig(clips_dir=tmp_path, dry_run=True, quiet=True),
        extractor=extractor,
    ).run()

    assert capsys.readouterr().out == ""


def test_runner_dry_run_keeps_files_and_writes_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dedupe, "require_ffmpeg", lambda: None)
    clips = [tmp_path / f"clip_{index}.mp4" for index in range(4)]
    for clip in clips:
        clip.write_text("fake", encoding="utf-8")
    extractor = StaticExtractor(
        {
            clip.name: feature(
                clip,
                semantic=(1.0 if index < 2 else 0.0, 1.0 if index >= 2 else 0.0),
                motion_strength=float(index),
                quality_score=float(10 - index),
            )
            for index, clip in enumerate(clips)
        }
    )

    result = DedupeRunner(
        DedupeConfig(clips_dir=tmp_path, keep_ratio=0.5, dry_run=True),
        extractor=extractor,
    ).run()

    assert result.total == 4
    assert len(result.kept) == 2
    assert len(result.rejected) == 2
    assert all(clip.exists() for clip in clips)
    manifest = json.loads((tmp_path / "dedupe_manifest.json").read_text(encoding="utf-8"))
    assert manifest["summary"]["kept"] == 2
    assert manifest["summary"]["moved"] == 0


def test_runner_moves_rejected_preserving_nested_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dedupe, "require_ffmpeg", lambda: None)
    nested = tmp_path / "nested"
    nested.mkdir()
    keep = tmp_path / "keep.mp4"
    reject = nested / "reject.mp4"
    keep.write_text("keep", encoding="utf-8")
    reject.write_text("reject", encoding="utf-8")
    extractor = StaticExtractor(
        {
            "keep.mp4": feature(keep, quality_score=10.0),
            "reject.mp4": feature(
                reject,
                semantic=(0.0, 1.0),
                tags=(0.0, 1.0),
                motion=(0.0, 1.0),
                style=(0.0, 1.0),
                motion_strength=10.0,
                quality_score=1.0,
            ),
        }
    )

    result = DedupeRunner(
        DedupeConfig(clips_dir=tmp_path, keep_ratio=0.5, recursive=True),
        extractor=extractor,
    ).run()

    assert result.kept == [keep.resolve()]
    assert not reject.exists()
    moved_to = tmp_path / ".dedupe_rejected" / "nested" / "reject.mp4"
    assert moved_to.exists()
    assert result.rejected[0].moved_to == moved_to


def test_openclip_dependency_error_mentions_dedupe_extra(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "open_clip":
            raise ModuleNotFoundError("No module named 'open_clip'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    extractor = ClipFeatureExtractor(DedupeConfig(clips_dir=tmp_path))

    with pytest.raises(DedupeDependencyError, match="uv sync --extra dedupe"):
        extractor._load_clip()
