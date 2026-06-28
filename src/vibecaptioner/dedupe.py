from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from vibecaptioner.media import probe_video, require_ffmpeg
from vibecaptioner.motion_filter import (
    MOTION_METRIC_VERSION,
    MotionFilterDependencyError,
    TorchvisionRaftMotionEstimator,
    motion_features_from_frames,
)
from vibecaptioner.schema import ClipMetadata


VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov", ".mkv"}
SIMILARITY_WEIGHTS = {
    "semantic": 0.45,
    "tags": 0.25,
    "motion": 0.20,
    "style": 0.10,
}
DEFAULT_CLIP_MODEL = "ViT-B-32"
DEFAULT_CLIP_PRETRAINED = "laion2b_s34b_b79k"
DEFAULT_WD_REPO = "SmilingWolf/wd-v1-4-convnext-tagger-v2"
DEFAULT_WD_MODEL = "model.onnx"
DEFAULT_WD_TAGS = "selected_tags.csv"
DEDUPE_FEATURE_VERSION = "frame-count-balance-v1"
FRAME_COUNT_BALANCE_WEIGHT = 0.04


class DedupeError(RuntimeError):
    pass


class DedupeDependencyError(DedupeError):
    pass


class FeatureExtractor(Protocol):
    def extract(self, clip: Path) -> "ClipFeatures":
        pass


@dataclass(frozen=True)
class SampledClip:
    path: Path
    frames: list[Any]
    metadata: ClipMetadata
    total_frames: int


@dataclass(frozen=True)
class DedupeConfig:
    clips_dir: Path
    keep_ratio: float = 0.7
    recursive: bool = False
    rejected_dir: Path | None = None
    manifest_path: Path | None = None
    cache_dir: Path | None = None
    sample_frames: int = 8
    model_batch_size: int = 32
    device: str = "auto"
    seed: int | None = None
    force_recompute: bool = False
    dry_run: bool = False
    quiet: bool = False
    clip_model: str = DEFAULT_CLIP_MODEL
    clip_pretrained: str = DEFAULT_CLIP_PRETRAINED
    wd_repo: str = DEFAULT_WD_REPO
    wd_model: str = DEFAULT_WD_MODEL
    wd_tags: str = DEFAULT_WD_TAGS

    def __post_init__(self) -> None:
        validate_keep_ratio(self.keep_ratio)
        if self.sample_frames < 1:
            raise ValueError("sample_frames must be at least 1")
        if self.model_batch_size < 1:
            raise ValueError("model_batch_size must be at least 1")
        if self.device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("device must be one of: auto, cpu, cuda, mps")

    @property
    def resolved_rejected_dir(self) -> Path:
        return self.rejected_dir or self.clips_dir / ".dedupe_rejected"

    @property
    def resolved_manifest_path(self) -> Path:
        return self.manifest_path or self.clips_dir / "dedupe_manifest.json"

    @property
    def resolved_cache_dir(self) -> Path:
        return self.cache_dir or self.clips_dir / ".dedupe_cache"


@dataclass(frozen=True)
class ClipFeatures:
    path: Path
    semantic: tuple[float, ...]
    tags: tuple[float, ...]
    motion: tuple[float, ...]
    style: tuple[float, ...]
    motion_strength: float
    quality_score: float
    summary: dict[str, Any] = field(default_factory=dict)

    def with_path(self, path: Path) -> "ClipFeatures":
        return ClipFeatures(
            path=path,
            semantic=self.semantic,
            tags=self.tags,
            motion=self.motion,
            style=self.style,
            motion_strength=self.motion_strength,
            quality_score=self.quality_score,
            summary=self.summary,
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "path": str(self.path.resolve()),
            "semantic": list(self.semantic),
            "tags": list(self.tags),
            "motion": list(self.motion),
            "style": list(self.style),
            "motion_strength": self.motion_strength,
            "quality_score": self.quality_score,
            "summary": self.summary,
        }

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> "ClipFeatures":
        return cls(
            path=Path(payload["path"]),
            semantic=tuple(float(value) for value in payload.get("semantic", [])),
            tags=tuple(float(value) for value in payload.get("tags", [])),
            motion=tuple(float(value) for value in payload.get("motion", [])),
            style=tuple(float(value) for value in payload.get("style", [])),
            motion_strength=float(payload.get("motion_strength", 0.0)),
            quality_score=float(payload.get("quality_score", 0.0)),
            summary=dict(payload.get("summary") or {}),
        )


@dataclass(frozen=True)
class SimilarityBreakdown:
    semantic: float
    tags: float
    motion: float
    style: float
    total: float

    def to_json(self) -> dict[str, float]:
        return {
            "semantic": round(self.semantic, 6),
            "tags": round(self.tags, 6),
            "motion": round(self.motion, 6),
            "style": round(self.style, 6),
            "total": round(self.total, 6),
        }


@dataclass(frozen=True)
class DuplicateRelationship:
    duplicate: Path
    representative: Path
    overlap_ratio: float
    reason: str = "metadata_overlap"

    def to_json(self) -> dict[str, Any]:
        return {
            "duplicate": str(self.duplicate.resolve()),
            "representative": str(self.representative.resolve()),
            "overlap_ratio": round(self.overlap_ratio, 6),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class RejectedClip:
    path: Path
    reason: str
    motion_bin: int
    nearest_kept: Path | None
    similarity: SimilarityBreakdown | None
    duplicate_of: Path | None = None
    moved_to: Path | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "path": str(self.path.resolve()),
            "reason": self.reason,
            "motion_bin": self.motion_bin,
            "nearest_kept": str(self.nearest_kept.resolve()) if self.nearest_kept else None,
            "similarity": self.similarity.to_json() if self.similarity else None,
            "duplicate_of": str(self.duplicate_of.resolve()) if self.duplicate_of else None,
            "moved_to": str(self.moved_to.resolve()) if self.moved_to else None,
        }


@dataclass(frozen=True)
class DedupeResult:
    total: int
    target_keep: int
    kept: list[Path]
    rejected: list[RejectedClip]
    manifest_path: Path
    rejected_dir: Path
    duplicate_relationships: list[DuplicateRelationship]
    dry_run: bool


class DedupeRunner:
    def __init__(
        self,
        config: DedupeConfig,
        *,
        extractor: FeatureExtractor | None = None,
    ) -> None:
        self.config = config
        self.extractor = extractor

    def run(self) -> DedupeResult:
        mode = "dry run" if self.config.dry_run else "run"
        self._log(f"dedupe: starting {mode} in {self.config.clips_dir.resolve()}")
        require_ffmpeg()
        clips = discover_video_clips(self.config.clips_dir, recursive=self.config.recursive)
        target_keep = target_keep_count(len(clips), self.config.keep_ratio)
        self._log(
            f"dedupe: found {format_count(len(clips), 'clip')}; "
            f"target keep count is {target_keep}"
            + (" (dry run: files will not be moved)" if self.config.dry_run else "")
        )
        if not clips:
            result = DedupeResult(
                total=0,
                target_keep=0,
                kept=[],
                rejected=[],
                manifest_path=self.config.resolved_manifest_path,
                rejected_dir=self.config.resolved_rejected_dir,
                duplicate_relationships=[],
                dry_run=self.config.dry_run,
            )
            self._log(f"dedupe: writing manifest to {result.manifest_path}")
            self._write_manifest(result, {}, {})
            return result

        extractor = self.extractor
        if extractor is None:
            self._log("dedupe: initializing feature extractor")
            extractor = ClipFeatureExtractor(self.config)
            self.extractor = extractor
        self._log("dedupe: extracting clip features")
        features = {
            clip.resolve(): feature.with_path(clip.resolve())
            for clip, feature in zip(clips, extract_features(extractor, clips))
        }
        self._log("dedupe: feature extraction complete; checking metadata overlaps")
        metadata = load_collection_metadata(self.config.clips_dir / "metadata.jsonl")
        duplicate_relationships = find_metadata_duplicates(features, metadata)
        duplicate_paths = {relationship.duplicate.resolve() for relationship in duplicate_relationships}
        candidate_features = {
            path: feature for path, feature in features.items() if path not in duplicate_paths
        }

        self._log(
            f"dedupe: selecting {min(target_keep, len(candidate_features))} diverse clips "
            f"from {len(candidate_features)} candidates"
        )
        selected = select_diverse_clips(
            list(candidate_features.values()),
            min(target_keep, len(candidate_features)),
            seed=self.config.seed,
            progress=self._report_selection_progress,
        )
        selected_paths = {path.resolve() for path in selected}
        motion_bins = assign_motion_bins(list(features.values()))
        duplicate_by_path = {
            relationship.duplicate.resolve(): relationship for relationship in duplicate_relationships
        }

        rejected_paths = [path for path in features if path not in selected_paths]
        self._log(f"dedupe: comparing {len(rejected_paths)} rejected clips to the kept set")
        rejected = []
        for index, path in enumerate(
            sorted(rejected_paths, key=lambda item: str(item)),
            start=1,
        ):
            rejected.append(
                self._build_rejection(
                    path,
                    features,
                    selected_paths,
                    motion_bins,
                    duplicate_by_path.get(path),
                )
            )
            if progress_checkpoint(index, len(rejected_paths)):
                self._log(
                    f"dedupe: rejection comparison progress [{index}/{len(rejected_paths)}]"
                )
        if rejected and not self.config.dry_run:
            self._log(f"dedupe: moving {len(rejected)} rejected clips")
        moved_rejected = self._move_rejected(rejected)
        result = DedupeResult(
            total=len(clips),
            target_keep=target_keep,
            kept=sorted(selected_paths, key=lambda item: str(item)),
            rejected=moved_rejected,
            manifest_path=self.config.resolved_manifest_path,
            rejected_dir=self.config.resolved_rejected_dir,
            duplicate_relationships=duplicate_relationships,
            dry_run=self.config.dry_run,
        )
        self._log(f"dedupe: writing manifest to {result.manifest_path}")
        self._write_manifest(result, features, motion_bins)
        return result

    def _log(self, message: str) -> None:
        if not self.config.quiet:
            print(message, flush=True)

    def _report_selection_progress(self, completed: int, total: int) -> None:
        if progress_checkpoint(completed, total):
            self._log(f"dedupe: selection progress [{completed}/{total}]")

    def _build_rejection(
        self,
        path: Path,
        features: dict[Path, ClipFeatures],
        selected_paths: set[Path],
        motion_bins: dict[Path, int],
        duplicate_relationship: DuplicateRelationship | None,
    ) -> RejectedClip:
        nearest_path: Path | None = None
        nearest_similarity: SimilarityBreakdown | None = None
        if selected_paths:
            nearest_path, nearest_similarity = nearest_kept_clip(
                features[path],
                [features[selected] for selected in selected_paths],
            )
        return RejectedClip(
            path=path,
            reason=duplicate_relationship.reason if duplicate_relationship else "diversity_trim",
            motion_bin=motion_bins.get(path, 0),
            nearest_kept=nearest_path,
            similarity=nearest_similarity,
            duplicate_of=duplicate_relationship.representative if duplicate_relationship else None,
        )

    def _move_rejected(self, rejected: list[RejectedClip]) -> list[RejectedClip]:
        if self.config.dry_run:
            return rejected

        moved: list[RejectedClip] = []
        rejected_dir = self.config.resolved_rejected_dir
        rejected_dir.mkdir(parents=True, exist_ok=True)
        for item in rejected:
            destination = unique_destination(
                rejected_dir / safe_relative_path(self.config.clips_dir, item.path)
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(item.path), str(destination))
            moved.append(
                RejectedClip(
                    path=item.path,
                    reason=item.reason,
                    motion_bin=item.motion_bin,
                    nearest_kept=item.nearest_kept,
                    similarity=item.similarity,
                    duplicate_of=item.duplicate_of,
                    moved_to=destination,
                )
            )
        return moved

    def _write_manifest(
        self,
        result: DedupeResult,
        features: dict[Path, ClipFeatures],
        motion_bins: dict[Path, int],
    ) -> None:
        selected = set(result.kept)
        payload = {
            "config": {
                "clips_dir": str(self.config.clips_dir.resolve()),
                "keep_ratio": self.config.keep_ratio,
                "recursive": self.config.recursive,
                "rejected_dir": str(result.rejected_dir.resolve()),
                "manifest": str(result.manifest_path.resolve()),
                "cache_dir": str(self.config.resolved_cache_dir.resolve()),
                "sample_frames": self.config.sample_frames,
                "model_batch_size": self.config.model_batch_size,
                "device": self.config.device,
                "seed": self.config.seed,
                "frame_count_balance_weight": FRAME_COUNT_BALANCE_WEIGHT,
                "force_recompute": self.config.force_recompute,
                "dry_run": self.config.dry_run,
                "clip_model": self.config.clip_model,
                "clip_pretrained": self.config.clip_pretrained,
                "wd_repo": self.config.wd_repo,
                "wd_model": self.config.wd_model,
            },
            "summary": {
                "total": result.total,
                "target_keep": result.target_keep,
                "kept": len(result.kept),
                "rejected": len(result.rejected),
                "hard_duplicates": len(result.duplicate_relationships),
                "moved": sum(1 for item in result.rejected if item.moved_to is not None),
            },
            "kept": [
                clip_manifest_entry(path, features[path], motion_bins.get(path, 0))
                for path in sorted(selected, key=lambda item: str(item))
            ],
            "rejected": [item.to_json() for item in result.rejected],
            "duplicate_relationships": [
                relationship.to_json() for relationship in result.duplicate_relationships
            ],
        }
        write_json_atomic(result.manifest_path, payload)


class ClipFeatureExtractor:
    def __init__(self, config: DedupeConfig) -> None:
        self.config = config
        self._np: Any | None = None
        self._cv2: Any | None = None
        self._torch: Any | None = None
        self._motion_estimator: Any | None = None
        self._pil_image: Any | None = None
        self._clip_model: Any | None = None
        self._clip_preprocess: Any | None = None
        self._wd_session: Any | None = None
        self._wd_input_name: str | None = None
        self._wd_input_size: int | None = None
        self._wd_tag_names: list[str] | None = None
        self.resolved_device = self._resolve_device(config.device)

    def extract(self, clip: Path) -> ClipFeatures:
        return self.extract_many([clip])[0]

    def extract_many(self, clips: list[Path]) -> list[ClipFeatures]:
        results: dict[Path, ClipFeatures] = {}
        sampled_clips: list[SampledClip] = []
        self._log(f"dedupe: checking the feature cache for {format_count(len(clips), 'clip')}")
        for index, clip in enumerate(clips, start=1):
            resolved = clip.resolve()
            cache_path = self._cache_path(clip)
            if not self.config.force_recompute and cache_path.exists():
                results[resolved] = ClipFeatures.from_json(
                    json.loads(cache_path.read_text(encoding="utf-8"))
                ).with_path(resolved)
                continue
            if index == 1 or progress_checkpoint(index, len(clips)):
                self._log(f"dedupe: sampling frames [{index}/{len(clips)}] {clip.name}")
            sampled_clips.append(self._sample_clip(clip))

        self._log(
            f"dedupe: feature cache has {format_count(len(results), 'hit')}; "
            f"computing {format_count(len(sampled_clips), 'clip')}"
        )
        if sampled_clips:
            self._log("dedupe: computing semantic embeddings")
            semantic_by_path = self._semantic_embeddings(sampled_clips)
            self._log("dedupe: computing anime tags")
            tags_by_path = self._anime_tags_many(sampled_clips)
            self._log("dedupe: computing motion and style features")
            for index, sampled in enumerate(sampled_clips, start=1):
                results[sampled.path] = self._build_features(
                    sampled,
                    semantic_by_path[sampled.path],
                    *tags_by_path[sampled.path],
                )
                if progress_checkpoint(index, len(sampled_clips)):
                    self._log(
                        f"dedupe: motion/style progress [{index}/{len(sampled_clips)}]"
                    )

        return [results[clip.resolve()] for clip in clips]

    def _build_features(
        self,
        sampled: SampledClip,
        semantic: list[float],
        tags: list[float],
        top_tags: list[dict[str, Any]],
    ) -> ClipFeatures:
        metadata = sampled.metadata
        motion, motion_summary = self._motion_features(sampled.frames)
        style, style_summary = self._style_features(sampled.frames)
        quality_score = quality_from_summary(metadata.width, metadata.height, style_summary)
        summary = {
            "duration_seconds": metadata.duration_seconds,
            "frame_count": sampled.total_frames,
            "width": metadata.width,
            "height": metadata.height,
            "fps": metadata.fps,
            "sampled_frames": len(sampled.frames),
            "top_tags": top_tags,
            "quality_score": round(quality_score, 6),
            **motion_summary,
            **style_summary,
        }
        feature = ClipFeatures(
            path=sampled.path,
            semantic=tuple(float(value) for value in semantic),
            tags=tuple(float(value) for value in tags),
            motion=tuple(float(value) for value in motion),
            style=tuple(float(value) for value in style),
            motion_strength=float(motion_summary["motion_strength"]),
            quality_score=quality_score,
            summary=summary,
        )
        cache_path = self._cache_path(sampled.path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(cache_path, feature.to_json())
        return feature

    def _sample_clip(self, clip: Path) -> SampledClip:
        cv2 = self._require_cv2()
        capture = cv2.VideoCapture(str(clip))
        if not capture.isOpened():
            raise DedupeError(f"could not open video clip: {clip}")
        try:
            total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            if total_frames > 0:
                indexes = sample_frame_indexes(total_frames, self.config.sample_frames)
                frames = []
                for index in indexes:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                    ok, frame = capture.read()
                    if ok and frame is not None:
                        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if frames:
                    metadata = self._metadata_from_capture(
                        clip,
                        frames,
                        fps=fps,
                        width=width,
                        height=height,
                        total_frames=total_frames,
                    )
                    return SampledClip(
                        path=clip.resolve(),
                        frames=frames,
                        metadata=metadata,
                        total_frames=total_frames,
                    )

            frames = []
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            stride = max(1, int(total_frames / self.config.sample_frames)) if total_frames else 1
            position = 0
            while len(frames) < self.config.sample_frames:
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                if position % stride == 0:
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                position += 1
            if not frames:
                raise DedupeError(f"could not read frames from video clip: {clip}")
            metadata = self._metadata_from_capture(
                clip,
                frames,
                fps=fps,
                width=width,
                height=height,
                total_frames=total_frames or len(frames),
            )
            return SampledClip(
                path=clip.resolve(),
                frames=frames,
                metadata=metadata,
                total_frames=total_frames or len(frames),
            )
        finally:
            capture.release()

    def _metadata_from_capture(
        self,
        clip: Path,
        frames: list[Any],
        *,
        fps: float,
        width: int,
        height: int,
        total_frames: int,
    ) -> ClipMetadata:
        if frames and (width <= 0 or height <= 0):
            height, width = frames[0].shape[:2]
        duration_seconds = (total_frames / fps) if fps > 0 and total_frames > 0 else 0.0
        if width > 0 and height > 0:
            return ClipMetadata(
                filename=clip.name,
                path=str(clip.resolve()),
                duration_seconds=duration_seconds,
                width=width,
                height=height,
                fps=max(0.0, fps),
            )

        try:
            return probe_video(clip)
        except Exception as exc:
            raise DedupeError(f"could not read metadata for video clip: {clip}") from exc

    def _semantic_embeddings(self, sampled_clips: list[SampledClip]) -> dict[Path, list[float]]:
        np = self._require_numpy()
        torch = self._require_torch()
        image_module = self._require_pillow()
        model, preprocess = self._load_clip()
        sums: dict[Path, Any] = {}
        counts: dict[Path, int] = {}
        pending_tensors = []
        pending_owners: list[Path] = []
        total_frames = sum(len(sampled.frames) for sampled in sampled_clips)
        processed_frames = 0

        def flush() -> None:
            nonlocal processed_frames
            if not pending_tensors:
                return
            batch = torch.stack(pending_tensors).to(self.resolved_device)
            with torch.no_grad():
                embeddings = model.encode_image(batch)
                embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            embeddings_np = np.asarray(embeddings.detach().cpu(), dtype=np.float32)
            for owner, vector in zip(pending_owners, embeddings_np):
                sums[owner] = vector if owner not in sums else sums[owner] + vector
                counts[owner] = counts.get(owner, 0) + 1
            previous_frames = processed_frames
            processed_frames += len(pending_owners)
            if progress_checkpoint(
                processed_frames,
                total_frames,
                previous=previous_frames,
            ):
                self._log(
                    f"dedupe: semantic progress [{processed_frames}/{total_frames} frames]"
                )
            pending_tensors.clear()
            pending_owners.clear()

        for sampled in sampled_clips:
            for frame in sampled.frames:
                pending_tensors.append(preprocess(image_module.fromarray(frame)))
                pending_owners.append(sampled.path)
                if len(pending_tensors) >= self.config.model_batch_size:
                    flush()
        flush()

        embeddings_by_path: dict[Path, list[float]] = {}
        for sampled in sampled_clips:
            embedding = sums[sampled.path] / max(1, counts.get(sampled.path, 1))
            norm = float(np.linalg.norm(embedding))
            if norm > 0:
                embedding = embedding / norm
            embeddings_by_path[sampled.path] = embedding.astype(np.float32).tolist()
        return embeddings_by_path

    def _anime_tags_many(
        self,
        sampled_clips: list[SampledClip],
    ) -> dict[Path, tuple[list[float], list[dict[str, Any]]]]:
        np = self._require_numpy()
        cv2 = self._require_cv2()
        session, input_name, input_size, tag_names = self._load_wd_tagger()
        sums: dict[Path, Any] = {}
        counts: dict[Path, int] = {}
        pending_frames = []
        pending_owners: list[Path] = []
        total_frames = sum(min(4, len(sampled.frames)) for sampled in sampled_clips)
        processed_frames = 0

        def flush() -> None:
            nonlocal processed_frames
            if not pending_frames:
                return
            batch = np.stack(pending_frames)
            outputs = session.run(None, {input_name: batch})
            probabilities = np.asarray(outputs[0], dtype=np.float32)
            if probabilities.ndim == 1:
                probabilities = probabilities.reshape(1, -1)
            probabilities = np.clip(probabilities, 0.0, 1.0)
            for owner, vector in zip(pending_owners, probabilities):
                sums[owner] = vector if owner not in sums else sums[owner] + vector
                counts[owner] = counts.get(owner, 0) + 1
            previous_frames = processed_frames
            processed_frames += len(pending_owners)
            if progress_checkpoint(
                processed_frames,
                total_frames,
                previous=previous_frames,
            ):
                self._log(f"dedupe: tag progress [{processed_frames}/{total_frames} frames]")
            pending_frames.clear()
            pending_owners.clear()

        for sampled in sampled_clips:
            selected_frames = evenly_spaced_items(
                sampled.frames,
                max_items=min(4, len(sampled.frames)),
            )
            for frame in selected_frames:
                pending_frames.append(preprocess_wd_frame(frame, input_size, np, cv2))
                pending_owners.append(sampled.path)
                if len(pending_frames) >= self.config.model_batch_size:
                    flush()
        flush()

        tags_by_path: dict[Path, tuple[list[float], list[dict[str, Any]]]] = {}
        for sampled in sampled_clips:
            probabilities = sums[sampled.path] / max(1, counts.get(sampled.path, 1))
            probabilities = probabilities.astype(np.float32)
            tags_by_path[sampled.path] = (
                probabilities.tolist(),
                top_tag_records(probabilities, tag_names),
            )
        return tags_by_path

    def _motion_features(self, frames: list[Any]) -> tuple[list[float], dict[str, float]]:
        try:
            return motion_features_from_frames(
                frames,
                self._require_numpy(),
                self._require_cv2(),
                self._require_motion_estimator(),
            )
        except MotionFilterDependencyError as exc:
            raise DedupeDependencyError(str(exc)) from exc

    def _style_features(self, frames: list[Any]) -> tuple[list[float], dict[str, float]]:
        np = self._require_numpy()
        cv2 = self._require_cv2()
        hsv_histograms = []
        edge_densities = []
        brightness = []
        saturation = []
        sharpness = []
        for frame in frames:
            small = resize_max_edge(frame, 256, cv2)
            hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
            hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 6, 6], [0, 180, 0, 256, 0, 256])
            hist = hist.reshape(-1).astype("float32")
            hist_sum = float(hist.sum())
            if hist_sum > 0:
                hist /= hist_sum
            hsv_histograms.append(hist)
            gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(gray, 80, 160)
            edge_densities.append(float(np.mean(edges > 0)))
            brightness.append(float(np.mean(hsv[..., 2]) / 255.0))
            saturation.append(float(np.mean(hsv[..., 1]) / 255.0))
            sharpness.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))

        hist_vector = np.mean(np.stack(hsv_histograms), axis=0)
        brightness_values = np.asarray(brightness, dtype=np.float32)
        saturation_values = np.asarray(saturation, dtype=np.float32)
        flash_proxy = (
            float(np.mean(np.abs(np.diff(brightness_values)))) if len(brightness_values) > 1 else 0.0
        )
        extra = np.asarray(
            [
                float(np.mean(edge_densities)),
                float(np.mean(brightness_values)),
                float(np.std(brightness_values)),
                float(np.mean(saturation_values)),
                float(np.std(saturation_values)),
                flash_proxy,
                min(float(np.mean(sharpness)) / 1000.0, 1.0),
            ],
            dtype=np.float32,
        )
        vector = np.concatenate([hist_vector.astype(np.float32), extra])
        return vector.tolist(), {
            "edge_density": round(float(extra[0]), 6),
            "brightness_mean": round(float(extra[1]), 6),
            "brightness_std": round(float(extra[2]), 6),
            "saturation_mean": round(float(extra[3]), 6),
            "saturation_std": round(float(extra[4]), 6),
            "flash_proxy": round(float(extra[5]), 6),
            "sharpness": round(float(np.mean(sharpness)), 6),
        }

    def _load_clip(self) -> tuple[Any, Any]:
        if self._clip_model is None:
            self._log(
                f"dedupe: loading OpenCLIP {self.config.clip_model} "
                "(the first run may download weights)"
            )
            try:
                import open_clip
            except ModuleNotFoundError as exc:
                raise DedupeDependencyError(
                    "OpenCLIP is required for clip dedupe. Install it with "
                    "`uv sync --extra dedupe` or `pip install open-clip-torch`."
                ) from exc
            model, _train_preprocess, preprocess = open_clip.create_model_and_transforms(
                self.config.clip_model,
                pretrained=self.config.clip_pretrained,
                device=self.resolved_device,
            )
            model.eval()
            self._clip_model = model
            self._clip_preprocess = preprocess
            self._log("dedupe: OpenCLIP model ready")
        return self._clip_model, self._clip_preprocess

    def _load_wd_tagger(self) -> tuple[Any, str, int, list[str]]:
        if self._wd_session is None:
            self._log("dedupe: loading WD anime tagger (the first run may download weights)")
            try:
                import onnxruntime as ort
                from huggingface_hub import hf_hub_download
            except ModuleNotFoundError as exc:
                raise DedupeDependencyError(
                    "The WD anime tagger requires huggingface-hub and onnxruntime. Install them "
                    "with `uv sync --extra dedupe`."
                ) from exc
            model_path = hf_hub_download(self.config.wd_repo, self.config.wd_model)
            tags_path = hf_hub_download(self.config.wd_repo, self.config.wd_tags)
            providers = ["CPUExecutionProvider"]
            if self.resolved_device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            session = ort.InferenceSession(model_path, providers=providers)
            input_meta = session.get_inputs()[0]
            input_shape = input_meta.shape
            input_size = next(
                (int(value) for value in input_shape if isinstance(value, int) and value > 8),
                448,
            )
            self._wd_session = session
            self._wd_input_name = input_meta.name
            self._wd_input_size = input_size
            self._wd_tag_names = load_wd_tag_names(tags_path)
            self._log("dedupe: WD anime tagger ready")
        return self._wd_session, self._wd_input_name, self._wd_input_size, self._wd_tag_names

    def _cache_path(self, clip: Path) -> Path:
        stat = clip.stat()
        payload = {
            "path": str(clip.resolve()),
            "mtime_ns": stat.st_mtime_ns,
            "size": stat.st_size,
            "feature_version": DEDUPE_FEATURE_VERSION,
            "sample_frames": self.config.sample_frames,
            "motion_metric": MOTION_METRIC_VERSION,
            "clip_model": self.config.clip_model,
            "clip_pretrained": self.config.clip_pretrained,
            "wd_repo": self.config.wd_repo,
            "wd_model": self.config.wd_model,
            "wd_tags": self.config.wd_tags,
        }
        digest = hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        return self.config.resolved_cache_dir / f"{digest}.json"

    def _resolve_device(self, requested: str) -> str:
        if requested != "auto":
            return requested
        try:
            torch = self._require_torch()
        except DedupeDependencyError:
            return "cpu"
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _require_numpy(self) -> Any:
        if self._np is None:
            try:
                import numpy as np
            except ModuleNotFoundError as exc:
                raise DedupeDependencyError(
                    "NumPy is required for clip dedupe. Install it with `uv sync --extra dedupe`."
                ) from exc
            self._np = np
        return self._np

    def _require_cv2(self) -> Any:
        if self._cv2 is None:
            try:
                import cv2
            except ModuleNotFoundError as exc:
                raise DedupeDependencyError(
                    "OpenCV is required for clip dedupe. Install it with `uv sync --extra dedupe`."
                ) from exc
            self._cv2 = cv2
        return self._cv2

    def _require_torch(self) -> Any:
        if self._torch is None:
            try:
                import torch
            except ModuleNotFoundError as exc:
                raise DedupeDependencyError(
                    "PyTorch is required for clip dedupe. Install it with `uv sync --extra dedupe`."
                ) from exc
            self._torch = torch
        return self._torch

    def _require_motion_estimator(self) -> Any:
        if self._motion_estimator is None:
            self._log(
                f"dedupe: loading RAFT motion model on {self.resolved_device} "
                "(the first run may download weights)"
            )
            self._motion_estimator = TorchvisionRaftMotionEstimator(
                self._require_numpy(),
                self._require_cv2(),
                device=self.resolved_device,
            )
            self._log("dedupe: RAFT motion model ready")
        return self._motion_estimator

    def _require_pillow(self) -> Any:
        if self._pil_image is None:
            try:
                from PIL import Image
            except ModuleNotFoundError as exc:
                raise DedupeDependencyError(
                    "Pillow is required for clip dedupe. Install it with `uv sync --extra dedupe`."
                ) from exc
            self._pil_image = Image
        return self._pil_image

    def _log(self, message: str) -> None:
        if not self.config.quiet:
            print(message, flush=True)


def validate_keep_ratio(value: float) -> None:
    if value <= 0 or value > 1:
        raise ValueError("keep_ratio must be greater than 0 and at most 1")


def progress_checkpoint(
    completed: int,
    total: int,
    *,
    previous: int | None = None,
    checkpoints: int = 20,
) -> bool:
    if completed <= 0 or total <= 0:
        return False
    if completed >= total:
        return True
    previous = max(0, completed - 1) if previous is None else max(0, previous)
    return (completed * checkpoints // total) > (previous * checkpoints // total)


def format_count(count: int, noun: str) -> str:
    suffix = "" if count == 1 else "s"
    return f"{count} {noun}{suffix}"


def target_keep_count(total: int, keep_ratio: float) -> int:
    validate_keep_ratio(keep_ratio)
    if total <= 0:
        return 0
    return min(total, max(1, math.ceil(total * keep_ratio)))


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


def extract_features(extractor: FeatureExtractor, clips: list[Path]) -> list[ClipFeatures]:
    extract_many = getattr(extractor, "extract_many", None)
    if callable(extract_many):
        return list(extract_many(clips))
    return [extractor.extract(clip) for clip in clips]


def assign_motion_bins(features: list[ClipFeatures], *, bin_count: int = 5) -> dict[Path, int]:
    if not features:
        return {}
    ordered = sorted(features, key=lambda feature: (feature.motion_strength, str(feature.path)))
    bins: dict[Path, int] = {}
    total = len(ordered)
    for rank, feature in enumerate(ordered):
        bins[feature.path.resolve()] = min(bin_count - 1, int(rank * bin_count / total))
    return bins


def assign_frame_count_bins(features: list[ClipFeatures]) -> dict[Path, int]:
    bins: dict[Path, int] = {}
    for feature in features:
        frame_count = feature_frame_count(feature)
        if frame_count > 0:
            bins[feature.path.resolve()] = frame_count
    return bins


def feature_frame_count(feature: ClipFeatures) -> int:
    for key in ("frame_count", "total_frames"):
        value = feature.summary.get(key)
        if value is None:
            continue
        try:
            frame_count = int(round(float(value)))
        except (TypeError, ValueError):
            continue
        if frame_count > 0:
            return frame_count

    try:
        duration = float(feature.summary.get("duration_seconds") or 0.0)
        fps = float(feature.summary.get("fps") or 0.0)
    except (TypeError, ValueError):
        return 0
    if duration <= 0 or fps <= 0:
        return 0
    return max(0, int(round(duration * fps)))


def count_bins(values: list[int]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def smoothed_bin_quotas(bin_counts: dict[int, int], target: int) -> dict[int, int]:
    if target <= 0:
        return {bin_index: 0 for bin_index in bin_counts}
    available = sum(bin_counts.values())
    target = min(target, available)
    weights = {bin_index: math.sqrt(count) for bin_index, count in bin_counts.items() if count > 0}
    total_weight = sum(weights.values())
    if total_weight <= 0:
        return {bin_index: 0 for bin_index in bin_counts}

    raw = {bin_index: target * weight / total_weight for bin_index, weight in weights.items()}
    quotas = {
        bin_index: min(bin_counts[bin_index], int(math.floor(value)))
        for bin_index, value in raw.items()
    }
    while sum(quotas.values()) < target:
        candidates = [
            (
                raw[bin_index] - quotas.get(bin_index, 0),
                bin_counts[bin_index] - quotas.get(bin_index, 0),
                -bin_index,
                bin_index,
            )
            for bin_index in weights
            if quotas.get(bin_index, 0) < bin_counts[bin_index]
        ]
        if not candidates:
            break
        _fraction, _remaining, _negative_bin, bin_index = max(candidates)
        quotas[bin_index] = quotas.get(bin_index, 0) + 1
    return {bin_index: quotas.get(bin_index, 0) for bin_index in bin_counts}


def motion_bin_quotas(bin_counts: dict[int, int], target: int) -> dict[int, int]:
    return smoothed_bin_quotas(bin_counts, target)


def select_diverse_clips(
    features: list[ClipFeatures],
    target: int,
    *,
    seed: int | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> list[Path]:
    if target <= 0 or not features:
        return []
    target = min(target, len(features))
    rng = random.Random(seed)
    motion_bins = assign_motion_bins(features)
    frame_count_bins = assign_frame_count_bins(features)
    counts: dict[int, int] = {}
    by_bin: dict[int, list[ClipFeatures]] = {}
    for feature in features:
        bin_index = motion_bins[feature.path.resolve()]
        counts[bin_index] = counts.get(bin_index, 0) + 1
        by_bin.setdefault(bin_index, []).append(feature)
    quotas = motion_bin_quotas(counts, target)
    frame_count_quotas = smoothed_bin_quotas(
        count_bins(list(frame_count_bins.values())),
        min(target, len(frame_count_bins)),
    )
    selected: list[ClipFeatures] = []
    selected_paths: set[Path] = set()
    remaining_by_bin = {
        bin_index: sorted(
            items,
            key=lambda feature: (-feature.quality_score, str(feature.path), rng.random()),
        )
        for bin_index, items in by_bin.items()
    }

    while len(selected) < target and any(quotas.get(bin_index, 0) > 0 for bin_index in quotas):
        selected_frame_count_bins = selected_bin_counts(selected, frame_count_bins)
        best_feature: ClipFeatures | None = None
        best_score = -1.0
        best_bin = -1
        for bin_index, quota in quotas.items():
            if quota <= 0:
                continue
            pool = [
                feature
                for feature in remaining_by_bin.get(bin_index, [])
                if feature.path.resolve() not in selected_paths
            ]
            if not pool:
                continue
            candidate = max(
                pool,
                key=lambda feature: selection_score(
                    feature,
                    selected,
                    frame_count_bins,
                    frame_count_quotas,
                    selected_frame_count_bins,
                ),
            )
            score = selection_score(
                candidate,
                selected,
                frame_count_bins,
                frame_count_quotas,
                selected_frame_count_bins,
            )
            if score > best_score or (
                math.isclose(score, best_score)
                and (candidate.quality_score, str(candidate.path)) > (
                    best_feature.quality_score if best_feature else -1.0,
                    str(best_feature.path) if best_feature else "",
                )
            ):
                best_feature = candidate
                best_score = score
                best_bin = bin_index
        if best_feature is None:
            break
        selected.append(best_feature)
        selected_paths.add(best_feature.path.resolve())
        quotas[best_bin] -= 1
        if progress is not None:
            progress(len(selected), target)

    if len(selected) < target:
        leftovers = [
            feature for feature in features if feature.path.resolve() not in selected_paths
        ]
        while len(selected) < target and leftovers:
            selected_frame_count_bins = selected_bin_counts(selected, frame_count_bins)
            feature = max(
                leftovers,
                key=lambda candidate: selection_score(
                    candidate,
                    selected,
                    frame_count_bins,
                    frame_count_quotas,
                    selected_frame_count_bins,
                ),
            )
            selected.append(feature)
            selected_paths.add(feature.path.resolve())
            if progress is not None:
                progress(len(selected), target)
            leftovers = [
                leftover for leftover in leftovers if leftover.path.resolve() not in selected_paths
            ]

    return [feature.path.resolve() for feature in selected]


def selected_bin_counts(selected: list[ClipFeatures], bins: dict[Path, int]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for feature in selected:
        bin_index = bins.get(feature.path.resolve())
        if bin_index is None:
            continue
        counts[bin_index] = counts.get(bin_index, 0) + 1
    return counts


def selection_score(
    candidate: ClipFeatures,
    selected: list[ClipFeatures],
    frame_count_bins: dict[Path, int],
    frame_count_quotas: dict[int, int],
    selected_frame_count_bins: dict[int, int],
) -> float:
    return diversity_score(candidate, selected) + frame_count_balance_bonus(
        candidate,
        frame_count_bins,
        frame_count_quotas,
        selected_frame_count_bins,
    )


def frame_count_balance_bonus(
    candidate: ClipFeatures,
    frame_count_bins: dict[Path, int],
    frame_count_quotas: dict[int, int],
    selected_frame_count_bins: dict[int, int],
) -> float:
    frame_count_bin = frame_count_bins.get(candidate.path.resolve())
    if frame_count_bin is None:
        return 0.0
    quota = frame_count_quotas.get(frame_count_bin, 0)
    if quota <= 0:
        return 0.0
    current = selected_frame_count_bins.get(frame_count_bin, 0)
    if current < quota:
        return FRAME_COUNT_BALANCE_WEIGHT * ((quota - current) / quota)
    overage = (current - quota + 1) / quota
    return -FRAME_COUNT_BALANCE_WEIGHT * min(1.0, overage)


def diversity_score(candidate: ClipFeatures, selected: list[ClipFeatures]) -> float:
    quality_bonus = 0.02 * candidate.quality_score
    if not selected:
        return 1.0 + quality_bonus
    nearest_similarity = max(weighted_similarity(candidate, item).total for item in selected)
    return (1.0 - nearest_similarity) + quality_bonus


def nearest_kept_clip(
    rejected: ClipFeatures,
    kept_features: list[ClipFeatures],
) -> tuple[Path | None, SimilarityBreakdown | None]:
    if not kept_features:
        return None, None
    nearest = max(kept_features, key=lambda feature: weighted_similarity(rejected, feature).total)
    return nearest.path.resolve(), weighted_similarity(rejected, nearest)


def weighted_similarity(left: ClipFeatures, right: ClipFeatures) -> SimilarityBreakdown:
    semantic = cosine_unit(left.semantic, right.semantic)
    tags = cosine_unit(left.tags, right.tags)
    motion_cosine = cosine_unit(left.motion, right.motion)
    strength_delta = abs(math.log1p(left.motion_strength) - math.log1p(right.motion_strength))
    motion_strength_similarity = math.exp(-strength_delta)
    motion = (0.7 * motion_cosine) + (0.3 * motion_strength_similarity)
    style = cosine_unit(left.style, right.style)
    total = (
        SIMILARITY_WEIGHTS["semantic"] * semantic
        + SIMILARITY_WEIGHTS["tags"] * tags
        + SIMILARITY_WEIGHTS["motion"] * motion
        + SIMILARITY_WEIGHTS["style"] * style
    )
    return SimilarityBreakdown(
        semantic=semantic,
        tags=tags,
        motion=motion,
        style=style,
        total=max(0.0, min(1.0, total)),
    )


def cosine_unit(left: tuple[float, ...] | list[float], right: tuple[float, ...] | list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm <= 0 or right_norm <= 0:
        return 0.0
    cosine = dot / (left_norm * right_norm)
    return max(0.0, min(1.0, cosine))


def load_collection_metadata(path: Path) -> dict[Path, dict[str, Any]]:
    if not path.exists():
        return {}
    metadata: dict[Path, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        output_file = row.get("output_file")
        if output_file:
            metadata[Path(output_file).resolve()] = row
    return metadata


def find_metadata_duplicates(
    features: dict[Path, ClipFeatures],
    metadata: dict[Path, dict[str, Any]],
    *,
    min_overlap_ratio: float = 0.5,
) -> list[DuplicateRelationship]:
    groups: dict[str, list[Path]] = {}
    for path in features:
        row = metadata.get(path.resolve())
        if not row:
            continue
        source_key = row.get("source_file") or row.get("post_id")
        if source_key is None:
            continue
        if row.get("clip_start_frame") is None or row.get("clip_end_frame") is None:
            continue
        groups.setdefault(str(source_key), []).append(path.resolve())

    relationships: list[DuplicateRelationship] = []
    for paths in groups.values():
        components = duplicate_components(paths, metadata, min_overlap_ratio=min_overlap_ratio)
        for component in components:
            if len(component) < 2:
                continue
            representative = max(
                sorted(component, key=lambda path: str(path)),
                key=lambda path: features[path].quality_score,
            )
            for duplicate in sorted(component, key=lambda item: str(item)):
                if duplicate == representative:
                    continue
                relationships.append(
                    DuplicateRelationship(
                        duplicate=duplicate,
                        representative=representative,
                        overlap_ratio=frame_overlap_ratio(metadata[duplicate], metadata[representative]),
                    )
                )
    return sorted(relationships, key=lambda item: str(item.duplicate))


def duplicate_components(
    paths: list[Path],
    metadata: dict[Path, dict[str, Any]],
    *,
    min_overlap_ratio: float,
) -> list[list[Path]]:
    parent = {path: path for path in paths}

    def find(path: Path) -> Path:
        while parent[path] != path:
            parent[path] = parent[parent[path]]
            path = parent[path]
        return path

    def union(left: Path, right: Path) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for index, left in enumerate(paths):
        for right in paths[index + 1 :]:
            if frame_overlap_ratio(metadata[left], metadata[right]) >= min_overlap_ratio:
                union(left, right)

    components: dict[Path, list[Path]] = {}
    for path in paths:
        components.setdefault(find(path), []).append(path)
    return list(components.values())


def frame_overlap_ratio(left: dict[str, Any], right: dict[str, Any]) -> float:
    left_start = int(left.get("clip_start_frame") or 0)
    left_end = int(left.get("clip_end_frame") or left_start)
    right_start = int(right.get("clip_start_frame") or 0)
    right_end = int(right.get("clip_end_frame") or right_start)
    overlap = max(0, min(left_end, right_end) - max(left_start, right_start))
    shorter = max(1, min(left_end - left_start, right_end - right_start))
    return overlap / shorter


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


def clip_manifest_entry(path: Path, feature: ClipFeatures, motion_bin: int) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "motion_bin": motion_bin,
        "feature_summary": feature.summary,
    }


def quality_from_summary(width: int, height: int, style_summary: dict[str, float]) -> float:
    area_score = min(math.log1p(width * height) / math.log1p(1920 * 1080), 1.5)
    sharpness_score = min(float(style_summary.get("sharpness", 0.0)) / 1000.0, 1.0)
    edge_score = min(float(style_summary.get("edge_density", 0.0)) * 4.0, 1.0)
    return (0.65 * area_score) + (0.25 * sharpness_score) + (0.10 * edge_score)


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


def preprocess_wd_frame(frame: Any, size: int, np: Any, cv2: Any) -> Any:
    height, width = frame.shape[:2]
    side = max(height, width)
    canvas = np.full((side, side, 3), 255, dtype=np.uint8)
    y = (side - height) // 2
    x = (side - width) // 2
    canvas[y : y + height, x : x + width] = frame
    resized = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    bgr = resized[:, :, ::-1].astype(np.float32)
    return bgr


def top_tag_records(probabilities: Any, tag_names: list[str]) -> list[dict[str, Any]]:
    top_indexes = probabilities.argsort()[-10:][::-1]
    return [
        {
            "tag": tag_names[index] if index < len(tag_names) else str(index),
            "score": float(probabilities[index]),
        }
        for index in top_indexes
        if probabilities[index] > 0
    ]


def load_wd_tag_names(path: str) -> list[str]:
    names: list[str] = []
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            names.append(row.get("name") or row.get("tag") or "")
    return names


def evenly_spaced_items(items: list[Any], *, max_items: int) -> list[Any]:
    if len(items) <= max_items:
        return items
    indexes = sample_frame_indexes(len(items), max_items)
    return [items[index] for index in indexes]


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)
