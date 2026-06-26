from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from vibecaptioner.schema import ClipMetadata


VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov", ".mkv"}
MOTION_METRIC_VERSION = "farneback-p90-v1"

MotionDecision = Literal["keep", "reject"]


class MotionFilterError(RuntimeError):
    pass


class MotionFilterDependencyError(MotionFilterError):
    pass


class MotionScoreExtractor(Protocol):
    def extract_many(self, clips: list[Path]) -> list["MotionScore"]:
        pass


@dataclass(frozen=True)
class MotionScore:
    path: Path
    motion_strength: float
    summary: dict[str, Any]

    def with_path(self, path: Path) -> "MotionScore":
        return MotionScore(
            path=path.resolve(),
            motion_strength=self.motion_strength,
            summary=self.summary,
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "path": str(self.path.resolve()),
            "motion_strength": self.motion_strength,
            "summary": self.summary,
        }

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> "MotionScore":
        return cls(
            path=Path(payload["path"]).resolve(),
            motion_strength=float(payload.get("motion_strength", 0.0)),
            summary=dict(payload.get("summary") or {}),
        )


@dataclass(frozen=True)
class MotionClassification:
    decision: MotionDecision
    reason: str


@dataclass(frozen=True)
class MotionFilterEntry:
    path: Path
    score: MotionScore
    classification: MotionClassification
    destination_paths: tuple[Path, ...] = ()
    groups: tuple[str, ...] = ()

    @property
    def decision(self) -> MotionDecision:
        return self.classification.decision

    @property
    def reason(self) -> str:
        return self.classification.reason

    def with_destinations(
        self,
        destination_paths: list[Path],
        groups: list[str] | None = None,
    ) -> "MotionFilterEntry":
        return MotionFilterEntry(
            path=self.path,
            score=self.score,
            classification=self.classification,
            destination_paths=tuple(destination.resolve() for destination in destination_paths),
            groups=tuple(groups or self.groups),
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "path": str(self.path.resolve()),
            "motion_strength": round(float(self.score.motion_strength), 6),
            "decision": self.decision,
            "reason": self.reason,
            "destination_paths": [str(path.resolve()) for path in self.destination_paths],
            "groups": list(self.groups),
            "motion_summary": self.score.summary,
        }


@dataclass(frozen=True)
class MotionFilterConfig:
    clips_dir: Path
    low_threshold: float | None = None
    high_threshold: float | None = None
    recursive: bool = False
    cache_dir: Path | None = None
    sample_frames: int = 8
    force_recompute: bool = False
    quiet: bool = False

    def __post_init__(self) -> None:
        validate_thresholds(self.low_threshold, self.high_threshold)
        if self.sample_frames < 1:
            raise ValueError("sample_frames must be at least 1")

    @property
    def resolved_cache_dir(self) -> Path:
        return self.cache_dir or self.clips_dir / ".motion_cache"


@dataclass(frozen=True)
class MotionPreviewConfig(MotionFilterConfig):
    output_dir: Path | None = None
    examples_per_group: int = 24

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.examples_per_group < 1:
            raise ValueError("examples_per_group must be at least 1")

    @property
    def resolved_output_dir(self) -> Path:
        return self.output_dir or self.clips_dir / ".motion_preview" / threshold_run_name(
            self.low_threshold,
            self.high_threshold,
        )


@dataclass(frozen=True)
class MotionPruneConfig(MotionFilterConfig):
    rejected_dir: Path | None = None

    @property
    def resolved_rejected_dir(self) -> Path:
        return self.rejected_dir or self.clips_dir / ".motion_rejected" / threshold_run_name(
            self.low_threshold,
            self.high_threshold,
        )


@dataclass(frozen=True)
class MotionFilterRunResult:
    total: int
    kept: int
    rejected: int
    too_still: int
    too_much_motion: int
    manifest_path: Path
    scores_path: Path
    output_dir: Path
    entries: list[MotionFilterEntry]
    copied: int = 0
    moved: int = 0


class OpenCVMotionScoreExtractor:
    def __init__(self, config: MotionFilterConfig) -> None:
        self.config = config
        self._np: Any | None = None
        self._cv2: Any | None = None

    def extract_many(self, clips: list[Path]) -> list[MotionScore]:
        scores: dict[Path, MotionScore] = {}
        for clip in clips:
            resolved = clip.resolve()
            cache_path = self._cache_path(clip)
            if not self.config.force_recompute and cache_path.exists():
                scores[resolved] = MotionScore.from_json(
                    json.loads(cache_path.read_text(encoding="utf-8"))
                ).with_path(resolved)
                continue
            score = self._score_clip(clip)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            write_json_atomic(cache_path, score.to_json())
            scores[resolved] = score
        return [scores[clip.resolve()] for clip in clips]

    def _score_clip(self, clip: Path) -> MotionScore:
        cv2 = self._require_cv2()
        frames, metadata, total_frames = sample_clip_frames(clip, self.config.sample_frames, cv2)
        _motion_vector, motion_summary = motion_features_from_frames(
            frames,
            self._require_numpy(),
            cv2,
        )
        summary = {
            "metric": MOTION_METRIC_VERSION,
            "duration_seconds": metadata.duration_seconds,
            "width": metadata.width,
            "height": metadata.height,
            "fps": metadata.fps,
            "total_frames": total_frames,
            "sampled_frames": len(frames),
            **motion_summary,
        }
        return MotionScore(
            path=clip.resolve(),
            motion_strength=float(motion_summary["motion_strength"]),
            summary=summary,
        )

    def _cache_path(self, clip: Path) -> Path:
        stat = clip.stat()
        payload = {
            "path": str(clip.resolve()),
            "mtime_ns": stat.st_mtime_ns,
            "size": stat.st_size,
            "sample_frames": self.config.sample_frames,
            "metric": MOTION_METRIC_VERSION,
        }
        digest = hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        return self.config.resolved_cache_dir / f"{digest}.json"

    def _require_numpy(self) -> Any:
        if self._np is None:
            try:
                import numpy as np
            except ModuleNotFoundError as exc:
                raise MotionFilterDependencyError(
                    "NumPy is required for motion filtering. Install it with "
                    "`uv sync --extra dedupe`."
                ) from exc
            self._np = np
        return self._np

    def _require_cv2(self) -> Any:
        if self._cv2 is None:
            try:
                import cv2
            except ModuleNotFoundError as exc:
                raise MotionFilterDependencyError(
                    "OpenCV is required for motion filtering. Install it with "
                    "`uv sync --extra dedupe`."
                ) from exc
            self._cv2 = cv2
        return self._cv2


class MotionPreviewRunner:
    def __init__(
        self,
        config: MotionPreviewConfig,
        *,
        extractor: MotionScoreExtractor | None = None,
    ) -> None:
        self.config = config
        self.extractor = extractor or OpenCVMotionScoreExtractor(config)

    def run(self) -> MotionFilterRunResult:
        clips = discover_video_clips(self.config.clips_dir, recursive=self.config.recursive)
        entries = classify_scores(
            clips,
            self.extractor.extract_many(clips),
            low_threshold=self.config.low_threshold,
            high_threshold=self.config.high_threshold,
        )
        selected = select_preview_examples(entries, self.config)
        copied: dict[Path, list[Path]] = {}
        groups: dict[Path, list[str]] = {}
        output_dir = self.config.resolved_output_dir

        for group, group_entries in selected.items():
            for entry in group_entries:
                destination = unique_destination(
                    output_dir / group / safe_relative_path(self.config.clips_dir, entry.path)
                )
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(entry.path, destination)
                copied.setdefault(entry.path.resolve(), []).append(destination)
                groups.setdefault(entry.path.resolve(), []).append(group)

        entries_with_destinations = [
            entry.with_destinations(
                copied.get(entry.path.resolve(), []),
                groups.get(entry.path.resolve(), []),
            )
            for entry in entries
        ]
        manifest_path = output_dir / "motion_preview_manifest.json"
        scores_path = output_dir / "motion_scores.csv"
        result = build_result(
            entries_with_destinations,
            manifest_path=manifest_path,
            scores_path=scores_path,
            output_dir=output_dir,
            copied=sum(len(paths) for paths in copied.values()),
        )
        write_outputs(
            result,
            mode="preview",
            config=self.config,
            extra_config={"examples_per_group": self.config.examples_per_group},
        )
        return result


class MotionPruneRunner:
    def __init__(
        self,
        config: MotionPruneConfig,
        *,
        extractor: MotionScoreExtractor | None = None,
    ) -> None:
        self.config = config
        self.extractor = extractor or OpenCVMotionScoreExtractor(config)

    def run(self) -> MotionFilterRunResult:
        clips = discover_video_clips(self.config.clips_dir, recursive=self.config.recursive)
        entries = classify_scores(
            clips,
            self.extractor.extract_many(clips),
            low_threshold=self.config.low_threshold,
            high_threshold=self.config.high_threshold,
        )
        moved: dict[Path, list[Path]] = {}
        rejected_dir = self.config.resolved_rejected_dir

        for entry in sorted(
            (item for item in entries if item.decision == "reject"),
            key=lambda item: str(item.path),
        ):
            destination = unique_destination(
                rejected_dir / safe_relative_path(self.config.clips_dir, entry.path)
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(entry.path), str(destination))
            moved.setdefault(entry.path.resolve(), []).append(destination)

        entries_with_destinations = [
            entry.with_destinations(moved.get(entry.path.resolve(), []))
            for entry in entries
        ]
        manifest_path = rejected_dir / "motion_prune_manifest.json"
        scores_path = rejected_dir / "motion_scores.csv"
        result = build_result(
            entries_with_destinations,
            manifest_path=manifest_path,
            scores_path=scores_path,
            output_dir=rejected_dir,
            moved=sum(len(paths) for paths in moved.values()),
        )
        write_outputs(result, mode="prune", config=self.config)
        return result


def validate_thresholds(low_threshold: float | None, high_threshold: float | None) -> None:
    if low_threshold is None and high_threshold is None:
        raise ValueError("at least one of low_threshold or high_threshold is required")
    if low_threshold is not None and low_threshold < 0:
        raise ValueError("low_threshold must be non-negative")
    if high_threshold is not None and high_threshold < 0:
        raise ValueError("high_threshold must be non-negative")
    if (
        low_threshold is not None
        and high_threshold is not None
        and low_threshold > high_threshold
    ):
        raise ValueError("low_threshold must be less than or equal to high_threshold")


def classify_motion_strength(
    motion_strength: float,
    *,
    low_threshold: float | None,
    high_threshold: float | None,
) -> MotionClassification:
    if low_threshold is not None and motion_strength < low_threshold:
        return MotionClassification(decision="reject", reason="too_still")
    if high_threshold is not None and motion_strength > high_threshold:
        return MotionClassification(decision="reject", reason="too_much_motion")
    return MotionClassification(decision="keep", reason="within_thresholds")


def classify_scores(
    clips: list[Path],
    scores: list[MotionScore],
    *,
    low_threshold: float | None,
    high_threshold: float | None,
) -> list[MotionFilterEntry]:
    score_by_path = {score.path.resolve(): score for score in scores}
    entries = []
    for clip in clips:
        score = score_by_path[clip.resolve()]
        entries.append(
            MotionFilterEntry(
                path=clip.resolve(),
                score=score,
                classification=classify_motion_strength(
                    score.motion_strength,
                    low_threshold=low_threshold,
                    high_threshold=high_threshold,
                ),
            )
        )
    return entries


def select_preview_examples(
    entries: list[MotionFilterEntry],
    config: MotionPreviewConfig,
) -> dict[str, list[MotionFilterEntry]]:
    limit = config.examples_per_group
    too_still = sorted(
        (entry for entry in entries if entry.reason == "too_still"),
        key=lambda entry: (entry.score.motion_strength, str(entry.path)),
    )
    too_much_motion = sorted(
        (entry for entry in entries if entry.reason == "too_much_motion"),
        key=lambda entry: (entry.score.motion_strength, str(entry.path)),
    )
    kept = [entry for entry in entries if entry.decision == "keep"]
    borderline_low = []
    borderline_high = []
    if config.low_threshold is not None:
        borderline_low = sorted(
            kept,
            key=lambda entry: (
                entry.score.motion_strength - config.low_threshold,
                str(entry.path),
            ),
        )
    if config.high_threshold is not None:
        borderline_high = sorted(
            kept,
            key=lambda entry: (
                config.high_threshold - entry.score.motion_strength,
                str(entry.path),
            ),
        )

    return {
        "too_still": spread_sample(too_still, limit),
        "too_much_motion": spread_sample(too_much_motion, limit),
        "borderline_low_kept": borderline_low[:limit],
        "borderline_high_kept": borderline_high[:limit],
    }


def build_result(
    entries: list[MotionFilterEntry],
    *,
    manifest_path: Path,
    scores_path: Path,
    output_dir: Path,
    copied: int = 0,
    moved: int = 0,
) -> MotionFilterRunResult:
    return MotionFilterRunResult(
        total=len(entries),
        kept=sum(1 for entry in entries if entry.decision == "keep"),
        rejected=sum(1 for entry in entries if entry.decision == "reject"),
        too_still=sum(1 for entry in entries if entry.reason == "too_still"),
        too_much_motion=sum(1 for entry in entries if entry.reason == "too_much_motion"),
        manifest_path=manifest_path,
        scores_path=scores_path,
        output_dir=output_dir,
        entries=entries,
        copied=copied,
        moved=moved,
    )


def write_outputs(
    result: MotionFilterRunResult,
    *,
    mode: str,
    config: MotionFilterConfig,
    extra_config: dict[str, Any] | None = None,
) -> None:
    payload = {
        "config": {
            "mode": mode,
            "clips_dir": str(config.clips_dir.resolve()),
            "recursive": config.recursive,
            "low_threshold": config.low_threshold,
            "high_threshold": config.high_threshold,
            "cache_dir": str(config.resolved_cache_dir.resolve()),
            "sample_frames": config.sample_frames,
            "force_recompute": config.force_recompute,
            **(extra_config or {}),
        },
        "summary": {
            "total": result.total,
            "kept": result.kept,
            "rejected": result.rejected,
            "too_still": result.too_still,
            "too_much_motion": result.too_much_motion,
            "copied": result.copied,
            "moved": result.moved,
        },
        "entries": [entry.to_json() for entry in result.entries],
    }
    write_json_atomic(result.manifest_path, payload)
    write_scores_csv(result.scores_path, result.entries)


def write_scores_csv(path: Path, entries: list[MotionFilterEntry]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "path",
                "motion_strength",
                "decision",
                "reason",
                "destination_paths",
                "motion_mean",
                "motion_p90",
                "motion_p99",
                "motion_active_ratio",
                "still_ratio",
                "sampled_frames",
            ],
        )
        writer.writeheader()
        for entry in entries:
            summary = entry.score.summary
            writer.writerow(
                {
                    "path": str(entry.path.resolve()),
                    "motion_strength": f"{entry.score.motion_strength:.6f}",
                    "decision": entry.decision,
                    "reason": entry.reason,
                    "destination_paths": ";".join(
                        str(destination.resolve()) for destination in entry.destination_paths
                    ),
                    "motion_mean": summary.get("motion_mean", ""),
                    "motion_p90": summary.get("motion_p90", ""),
                    "motion_p99": summary.get("motion_p99", ""),
                    "motion_active_ratio": summary.get("motion_active_ratio", ""),
                    "still_ratio": summary.get("still_ratio", ""),
                    "sampled_frames": summary.get("sampled_frames", ""),
                }
            )
    temporary.replace(path)


def sample_clip_frames(
    clip: Path,
    sample_frames: int,
    cv2: Any,
) -> tuple[list[Any], ClipMetadata, int]:
    capture = cv2.VideoCapture(str(clip))
    if not capture.isOpened():
        raise MotionFilterError(f"could not open video clip: {clip}")
    try:
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        frames = []
        if total_frames > 0:
            indexes = sample_frame_indexes(total_frames, sample_frames)
            for index in indexes:
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = capture.read()
                if ok and frame is not None:
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        else:
            while len(frames) < sample_frames:
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not frames:
            raise MotionFilterError(f"could not read frames from video clip: {clip}")
        if width <= 0 or height <= 0:
            height, width = frames[0].shape[:2]
        metadata = ClipMetadata(
            filename=clip.name,
            path=str(clip.resolve()),
            duration_seconds=(total_frames / fps) if fps > 0 and total_frames > 0 else 0.0,
            width=max(0, width),
            height=max(0, height),
            fps=max(0.0, fps),
        )
        return frames, metadata, total_frames or len(frames)
    finally:
        capture.release()


def motion_features_from_frames(
    frames: list[Any],
    np: Any,
    cv2: Any,
) -> tuple[list[float], dict[str, float]]:
    grays = [prepare_gray_frame(frame, cv2) for frame in frames]
    magnitudes = []
    pair_means = []
    if len(grays) >= 2:
        for previous, current in zip(grays, grays[1:]):
            flow = cv2.calcOpticalFlowFarneback(
                previous,
                current,
                None,
                0.5,
                3,
                15,
                3,
                5,
                1.2,
                0,
            )
            mag, _angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            magnitudes.append(mag.reshape(-1))
            pair_means.append(float(np.mean(mag)))
    if magnitudes:
        values = np.concatenate(magnitudes)
        mean = float(np.mean(values))
        std = float(np.std(values))
        p90 = float(np.percentile(values, 90))
        p99 = float(np.percentile(values, 99))
        active_ratio = float(np.mean(values > 1.0))
        still_ratio = float(np.mean(np.asarray(pair_means) < 0.2)) if pair_means else 1.0
    else:
        mean = std = p90 = p99 = active_ratio = 0.0
        still_ratio = 1.0
    motion_strength = p90
    vector = [
        math.log1p(mean),
        math.log1p(std),
        math.log1p(p90),
        math.log1p(p99),
        active_ratio,
        still_ratio,
    ]
    return vector, {
        "motion_strength": round(motion_strength, 6),
        "motion_mean": round(mean, 6),
        "motion_p90": round(p90, 6),
        "motion_p99": round(p99, 6),
        "motion_active_ratio": round(active_ratio, 6),
        "still_ratio": round(still_ratio, 6),
    }


def discover_video_clips(root: Path, *, recursive: bool = False) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix.lower() in VIDEO_EXTENSIONS else []
    pattern = "**/*" if recursive else "*"
    clips = []
    for path in root.glob(pattern):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        try:
            relative = path.relative_to(root)
        except ValueError:
            relative = Path(path.name)
        if any(part.startswith(".") for part in relative.parts[:-1]):
            continue
        clips.append(path)
    return sorted(clips)


def sample_frame_indexes(total_frames: int, sample_frames: int) -> list[int]:
    if total_frames <= 0:
        return []
    if sample_frames <= 1:
        return [total_frames // 2]
    if total_frames <= sample_frames:
        return list(range(total_frames))
    return [
        min(total_frames - 1, int(round(index * (total_frames - 1) / (sample_frames - 1))))
        for index in range(sample_frames)
    ]


def spread_sample(items: list[MotionFilterEntry], limit: int) -> list[MotionFilterEntry]:
    if len(items) <= limit:
        return items
    indexes = sample_frame_indexes(len(items), limit)
    return [items[index] for index in indexes]


def safe_relative_path(root: Path, path: Path) -> Path:
    try:
        return path.resolve().relative_to(root.resolve())
    except ValueError:
        return Path(path.name)


def unique_destination(path: Path) -> Path:
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    parent = path.parent
    counter = 1
    while True:
        candidate = parent / f"{stem}.{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def threshold_run_name(low_threshold: float | None, high_threshold: float | None) -> str:
    return f"low_{format_threshold(low_threshold)}__high_{format_threshold(high_threshold)}"


def format_threshold(value: float | None) -> str:
    if value is None:
        return "none"
    return f"{value:g}"


def prepare_gray_frame(frame: Any, cv2: Any) -> Any:
    small = resize_max_edge(frame, 160, cv2)
    return cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)


def resize_max_edge(frame: Any, max_edge: int, cv2: Any) -> Any:
    height, width = frame.shape[:2]
    edge = max(height, width)
    if edge <= max_edge:
        return frame
    scale = max_edge / edge
    return cv2.resize(
        frame,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)
