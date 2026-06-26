from __future__ import annotations

import json
import math
import random
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import httpx

from vibecaptioner.media import MediaError, probe_video, require_ffmpeg


SAKUGABOORU_API_URL = "https://www.sakugabooru.com/post.json"
VALID_VIDEO_EXTENSIONS = {"mp4", "webm", "mov", "mkv"}
DETECTOR_MODES = {"both", "pyscenedetect", "transnetv2"}
PYSCENEDETECT_MIN_SCENE_LEN = 1
PYSCENEDETECT_THRESHOLD_MULTIPLIERS = (0.7, 0.85, 1.0, 1.2)
TRANSNETV2_THRESHOLD_MULTIPLIERS = (0.8, 1.0, 1.2)


class SakugaCollectionError(RuntimeError):
    pass


@dataclass(frozen=True)
class SakugaPost:
    id: int
    tags: str
    file_ext: str
    file_url: str
    md5: str
    rating: str
    score: int | None = None
    source: str | None = None

    @classmethod
    def from_api(cls, payload: dict[str, Any]) -> "SakugaPost | None":
        file_url = payload.get("file_url")
        file_ext = str(payload.get("file_ext") or "").lower().lstrip(".")
        if not file_url or file_ext not in VALID_VIDEO_EXTENSIONS:
            return None
        return cls(
            id=int(payload["id"]),
            tags=str(payload.get("tags") or ""),
            file_ext=file_ext,
            file_url=str(file_url),
            md5=str(payload.get("md5") or payload["id"]),
            rating=str(payload.get("rating") or ""),
            score=_int_or_none(payload.get("score")),
            source=payload.get("source"),
        )

    @property
    def page_url(self) -> str:
        return f"https://www.sakugabooru.com/post/show/{self.id}"

    @property
    def download_filename(self) -> str:
        return f"{self.id}_{_safe_stem(self.md5)}.{self.file_ext}"


@dataclass(frozen=True)
class SceneInterval:
    start_frame: int
    end_frame: int

    def __post_init__(self) -> None:
        if self.start_frame < 0:
            raise ValueError("start_frame must be non-negative")
        if self.end_frame < self.start_frame:
            raise ValueError("end_frame must be greater than or equal to start_frame")

    @property
    def frame_count(self) -> int:
        return self.end_frame - self.start_frame

    def contains(self, frame: int) -> bool:
        return self.start_frame <= frame < self.end_frame

    def clamp(self, total_frames: int) -> "SceneInterval":
        return SceneInterval(
            start_frame=max(0, min(self.start_frame, total_frames)),
            end_frame=max(0, min(self.end_frame, total_frames)),
        )

    def to_json(self) -> dict[str, int]:
        return {"start_frame": self.start_frame, "end_frame": self.end_frame}


@dataclass(frozen=True)
class CombinedScene:
    interval: SceneInterval
    method: str
    pyscenedetect_interval: SceneInterval
    transnetv2_interval: SceneInterval


@dataclass(frozen=True)
class DetectorWindow:
    path: Path
    source_start_frame: int
    source_end_frame: int
    frame_count: int


@dataclass(frozen=True)
class ClipPlan:
    start_frame: int
    frame_count: int
    detector_interval: SceneInterval
    detector_method: str
    target_frame: int

    @property
    def end_frame(self) -> int:
        return self.start_frame + self.frame_count


@dataclass(frozen=True)
class CollectedClip:
    output_path: Path
    source_path: Path
    post: SakugaPost
    target_frame: int
    target_seconds: float
    clip_start_frame: int
    clip_end_frame: int
    frame_count: int
    fps: float
    scene_method: str
    pyscenedetect_interval: SceneInterval
    transnetv2_interval: SceneInterval

    def to_json(self) -> dict[str, Any]:
        return {
            "output_file": str(self.output_path.resolve()),
            "source_file": str(self.source_path.resolve()),
            "post_id": self.post.id,
            "post_url": self.post.page_url,
            "file_url": self.post.file_url,
            "tags": self.post.tags,
            "rating": self.post.rating,
            "score": self.post.score,
            "source": self.post.source,
            "target_frame": self.target_frame,
            "target_seconds": self.target_seconds,
            "clip_start_frame": self.clip_start_frame,
            "clip_end_frame": self.clip_end_frame,
            "frame_count": self.frame_count,
            "fps": self.fps,
            "scene_method": self.scene_method,
            "pyscenedetect_interval": self.pyscenedetect_interval.to_json(),
            "transnetv2_interval": self.transnetv2_interval.to_json(),
        }


@dataclass(frozen=True)
class RejectedVideo:
    post_id: int | None
    file_url: str | None
    reason: str

    def to_json(self) -> dict[str, Any]:
        return {"post_id": self.post_id, "file_url": self.file_url, "reason": self.reason}


@dataclass(frozen=True)
class SakugaCollectorConfig:
    query: str
    count: int
    output_dir: Path
    page_limit: int = 100
    max_pages: int = 50
    start_page: int = 1
    seed: int | None = None
    ratings: set[str] | None = None
    min_frames: int = 9
    max_frames: int = 81
    timestamp_attempts: int = 5
    detector_window_seconds: float = 12.0
    detector_max_edge: int = 480
    pyscenedetect_threshold: float = 27.0
    transnetv2_threshold: float = 0.5
    transnetv2_device: str = "cuda"
    detectors: str = "both"
    discard_downloads: bool = False
    quiet: bool = False

    @property
    def downloads_dir(self) -> Path:
        return self.output_dir / ".downloads"

    @property
    def detector_windows_dir(self) -> Path:
        return self.output_dir / ".detector_windows"

    @property
    def metadata_path(self) -> Path:
        return self.output_dir / "metadata.jsonl"

    @property
    def rejected_path(self) -> Path:
        return self.output_dir / "rejected.jsonl"


@dataclass(frozen=True)
class SakugaCollectionResult:
    collected: list[CollectedClip]
    rejected: list[RejectedVideo]
    metadata_path: Path
    rejected_path: Path


class SakugaClient:
    def __init__(
        self,
        api_url: str = SAKUGABOORU_API_URL,
        *,
        timeout: float = 60,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.api_url = api_url
        self.client = http_client or httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            headers={"User-Agent": "VibeCaptioner/0.1 (+https://www.sakugabooru.com)"},
        )

    def iter_posts(
        self,
        query: str,
        *,
        page_limit: int = 100,
        start_page: int = 1,
        max_pages: int = 50,
        ratings: set[str] | None = None,
    ) -> Iterable[SakugaPost]:
        page_limit = max(1, min(page_limit, 100))
        for page in range(start_page, start_page + max_pages):
            response = self.client.get(
                self.api_url,
                params={"tags": query, "limit": page_limit, "page": page},
            )
            response.raise_for_status()
            payload = response.json()
            if not payload:
                break
            for raw_post in payload:
                post = SakugaPost.from_api(raw_post)
                if post is None:
                    continue
                if ratings is not None and post.rating not in ratings:
                    continue
                yield post

    def download(self, post: SakugaPost, downloads_dir: Path) -> Path:
        downloads_dir.mkdir(parents=True, exist_ok=True)
        destination = downloads_dir / post.download_filename
        if destination.exists() and destination.stat().st_size > 0:
            return destination

        temporary = destination.with_suffix(destination.suffix + ".part")
        with self.client.stream("GET", post.file_url) as response:
            response.raise_for_status()
            with temporary.open("wb") as handle:
                for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
        temporary.replace(destination)
        return destination


class SakugaClipCollector:
    def __init__(self, config: SakugaCollectorConfig, client: SakugaClient | None = None) -> None:
        if config.count < 1:
            raise ValueError("count must be at least 1")
        if config.detectors not in DETECTOR_MODES:
            raise ValueError(f"detectors must be one of: {', '.join(sorted(DETECTOR_MODES))}")
        self.config = config
        self.client = client or SakugaClient()
        self.random = random.Random(config.seed)
        self._transnet_model: Any | None = None

    def run(self) -> SakugaCollectionResult:
        require_ffmpeg()
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        self.config.metadata_path.unlink(missing_ok=True)
        self.config.rejected_path.unlink(missing_ok=True)
        collected: list[CollectedClip] = []
        rejected: list[RejectedVideo] = []

        self._log(
            f"collecting {self.config.count} clips for query {self.config.query!r} "
            f"using detectors={self.config.detectors}, transnetv2_device={self.config.transnetv2_device}"
        )

        for post in self.client.iter_posts(
            self.config.query,
            page_limit=self.config.page_limit,
            start_page=self.config.start_page,
            max_pages=self.config.max_pages,
            ratings=self.config.ratings,
        ):
            if len(collected) >= self.config.count:
                break
            try:
                self._log(f"[post {post.id}] downloading {post.file_url}")
                started = time.monotonic()
                source_path = self.client.download(post, self.config.downloads_dir)
                self._log(
                    f"[post {post.id}] downloaded to {source_path} "
                    f"({source_path.stat().st_size / 1_000_000:.1f} MB, {time.monotonic() - started:.1f}s)"
                )
                clip = self._try_collect_from_post(post, source_path, index=len(collected) + 1)
                collected.append(clip)
                _append_jsonl(self.config.metadata_path, clip.to_json())
                self._log(
                    f"[post {post.id}] wrote {clip.output_path.name} "
                    f"({clip.frame_count} frames, method={clip.scene_method}); "
                    f"{len(collected)}/{self.config.count} collected"
                )
                if self.config.discard_downloads:
                    source_path.unlink(missing_ok=True)
            except Exception as exc:
                rejection = RejectedVideo(post_id=post.id, file_url=post.file_url, reason=str(exc))
                rejected.append(rejection)
                _append_jsonl(self.config.rejected_path, rejection.to_json())
                self._log(f"[post {post.id}] rejected: {exc}")

        if len(collected) < self.config.count:
            reason = f"exhausted query before collecting requested {self.config.count} clips"
            rejection = RejectedVideo(post_id=None, file_url=None, reason=reason)
            rejected.append(rejection)
            _append_jsonl(self.config.rejected_path, rejection.to_json())

        return SakugaCollectionResult(
            collected=collected,
            rejected=rejected,
            metadata_path=self.config.metadata_path,
            rejected_path=self.config.rejected_path,
        )

    def _try_collect_from_post(self, post: SakugaPost, source_path: Path, *, index: int) -> CollectedClip:
        self._log(f"[post {post.id}] probing video")
        metadata = probe_video(source_path)
        total_frames = count_video_frames(source_path, metadata.fps, metadata.duration_seconds)
        if total_frames < self.config.min_frames:
            raise SakugaCollectionError(f"video has only {total_frames} frames")
        self._log(
            f"[post {post.id}] video metadata: {metadata.width}x{metadata.height}, "
            f"{metadata.duration_seconds:.2f}s, {metadata.fps:.3f} fps, ~{total_frames} frames"
        )

        last_reason = "no timestamp produced a valid LTX frame count"
        for _ in range(self.config.timestamp_attempts):
            target_frame = self.random.randrange(0, total_frames)
            detector_window = render_detector_window(
                source_path,
                self.config.detector_windows_dir,
                target_frame=target_frame,
                total_frames=total_frames,
                fps=metadata.fps,
                window_seconds=self.config.detector_window_seconds,
                max_edge=self.config.detector_max_edge,
            )
            self._log(
                f"[post {post.id}] detector window frames "
                f"{detector_window.source_start_frame}-{detector_window.source_end_frame} "
                f"({detector_window.frame_count} frames)"
            )

            pyscenes = [SceneInterval(detector_window.source_start_frame, detector_window.source_end_frame)]
            transnet_scenes = [
                SceneInterval(detector_window.source_start_frame, detector_window.source_end_frame)
            ]
            if self.config.detectors in {"both", "pyscenedetect"}:
                self._log(f"[post {post.id}] running PySceneDetect on detector window")
                started = time.monotonic()
                pyscenes = offset_intervals(
                    detect_pyscenedetect_scenes(
                        detector_window.path,
                        total_frames=detector_window.frame_count,
                        threshold=self.config.pyscenedetect_threshold,
                        min_scene_len=PYSCENEDETECT_MIN_SCENE_LEN,
                    ),
                    offset=detector_window.source_start_frame,
                    total_frames=total_frames,
                )
                self._log(
                    f"[post {post.id}] PySceneDetect found {len(pyscenes)} local scenes "
                    f"({time.monotonic() - started:.1f}s)"
                )
            if self.config.detectors in {"both", "transnetv2"}:
                self._log(f"[post {post.id}] running TransNetV2 on detector window")
                started = time.monotonic()
                transnet_scenes = offset_intervals(
                    detect_transnetv2_scenes(
                        detector_window.path,
                        total_frames=detector_window.frame_count,
                        threshold=self.config.transnetv2_threshold,
                        model=self._get_transnet_model(),
                    ),
                    offset=detector_window.source_start_frame,
                    total_frames=total_frames,
                )
                self._log(
                    f"[post {post.id}] TransNetV2 found {len(transnet_scenes)} local scenes "
                    f"({time.monotonic() - started:.1f}s)"
                )

            combined = combine_detector_scenes(
                pyscenedetect_scenes=pyscenes,
                transnetv2_scenes=transnet_scenes,
                detector_mode=self.config.detectors,
                target_frame=target_frame,
                total_frames=total_frames,
                min_frames=self.config.min_frames,
            )
            plan = plan_ltx_clip(
                combined.interval,
                target_frame=target_frame,
                total_frames=total_frames,
                min_frames=self.config.min_frames,
                max_frames=self.config.max_frames,
                detector_method=combined.method,
            )
            if plan is None:
                last_reason = (
                    f"scene around frame {target_frame} has {combined.interval.frame_count} frames, "
                    f"which cannot satisfy LTX frame count constraints"
                )
                continue

            output_path = self._output_path(post, index, plan)
            self._log(
                f"[post {post.id}] extracting frames {plan.start_frame}-{plan.end_frame} "
                f"({plan.frame_count} frames)"
            )
            extract_ltx_clip(source_path, output_path, plan.start_frame, plan.frame_count)
            actual_frames = count_video_frames(
                output_path,
                metadata.fps,
                plan.frame_count / metadata.fps,
                exact=True,
            )
            if is_valid_ltx_frame_count(
                actual_frames,
                min_frames=self.config.min_frames,
                max_frames=self.config.max_frames,
            ):
                return CollectedClip(
                    output_path=output_path,
                    source_path=source_path,
                    post=post,
                    target_frame=target_frame,
                    target_seconds=target_frame / metadata.fps if metadata.fps else 0.0,
                    clip_start_frame=plan.start_frame,
                    clip_end_frame=plan.end_frame,
                    frame_count=actual_frames,
                    fps=metadata.fps,
                    scene_method=combined.method,
                    pyscenedetect_interval=combined.pyscenedetect_interval,
                    transnetv2_interval=combined.transnetv2_interval,
                )
            output_path.unlink(missing_ok=True)
            last_reason = f"ffmpeg produced {actual_frames} frames instead of requested {plan.frame_count}"

        raise SakugaCollectionError(last_reason)

    def _get_transnet_model(self) -> Any:
        if self._transnet_model is None:
            try:
                from transnetv2_pytorch import TransNetV2
            except ModuleNotFoundError as exc:
                raise SakugaCollectionError(
                    "TransNetV2 is not installed. Install collector dependencies with "
                    "`uv sync --extra collector` or `pip install transnetv2-pytorch`."
                ) from exc
            self._log(f"initializing TransNetV2 on {self.config.transnetv2_device}")
            self._transnet_model = TransNetV2(device=self.config.transnetv2_device)
        return self._transnet_model

    def _output_path(self, post: SakugaPost, index: int, plan: ClipPlan) -> Path:
        stem = f"{index:05d}_{post.id}_{_safe_stem(post.md5)[:10]}_f{plan.start_frame}_{plan.frame_count}"
        return self.config.output_dir / f"{stem}.mp4"

    def _log(self, message: str) -> None:
        if not self.config.quiet:
            print(message, flush=True)


def detect_pyscenedetect_scenes(
    video_path: Path,
    *,
    total_frames: int,
    threshold: float,
    min_scene_len: int,
) -> list[SceneInterval]:
    try:
        from scenedetect import detect
        from scenedetect.detectors import ContentDetector
    except ModuleNotFoundError as exc:
        raise SakugaCollectionError(
            "PySceneDetect is not installed. Install collector dependencies with "
            "`uv sync --extra collector` or `pip install scenedetect[opencv]`."
        ) from exc

    segmentations = []
    for scene_threshold in _expanded_thresholds(
        threshold,
        PYSCENEDETECT_THRESHOLD_MULTIPLIERS,
        min_value=1.0,
    ):
        scenes = detect(
            str(video_path),
            ContentDetector(threshold=scene_threshold, min_scene_len=max(1, min_scene_len)),
            show_progress=False,
            start_in_scene=True,
        )
        segmentations.append(
            [
                SceneInterval(int(start.get_frames()), int(end.get_frames())).clamp(total_frames)
                for start, end in scenes
            ]
        )
    return _merge_scene_segmentations(segmentations, total_frames)


def detect_transnetv2_scenes(
    video_path: Path,
    *,
    total_frames: int,
    threshold: float,
    model: Any,
) -> list[SceneInterval]:
    _video_frames, single_frame_predictions, _all_frame_predictions = model.predict_video(
        str(video_path), quiet=True
    )
    predictions = single_frame_predictions.cpu().detach().numpy()
    segmentations = []
    for scene_threshold in _expanded_thresholds(
        threshold,
        TRANSNETV2_THRESHOLD_MULTIPLIERS,
        min_value=0.01,
        max_value=0.99,
    ):
        raw_scenes = model.predictions_to_scenes(predictions, threshold=scene_threshold)
        scene_rows = raw_scenes.tolist() if hasattr(raw_scenes, "tolist") else raw_scenes
        segmentations.append(
            [
                SceneInterval(int(start), int(end) + 1).clamp(total_frames)
                for start, end in scene_rows
            ]
        )
    return _merge_scene_segmentations(segmentations, total_frames)


def offset_intervals(
    intervals: list[SceneInterval],
    *,
    offset: int,
    total_frames: int,
) -> list[SceneInterval]:
    return _normalize_intervals(
        [
            SceneInterval(
                interval.start_frame + offset,
                interval.end_frame + offset,
            )
            for interval in intervals
        ],
        total_frames,
    )


def combine_scene_intervals(
    pyscenedetect_scenes: list[SceneInterval],
    transnetv2_scenes: list[SceneInterval],
    *,
    target_frame: int,
    total_frames: int,
    min_frames: int,
) -> CombinedScene:
    full = SceneInterval(0, total_frames)
    py_interval = scene_containing(pyscenedetect_scenes, target_frame, total_frames)
    transnet_interval = scene_containing(transnetv2_scenes, target_frame, total_frames)
    py_contains = py_interval.contains(target_frame)
    transnet_contains = transnet_interval.contains(target_frame)

    if py_contains and transnet_contains:
        intersection = SceneInterval(
            max(py_interval.start_frame, transnet_interval.start_frame),
            min(py_interval.end_frame, transnet_interval.end_frame),
        )
        if intersection.contains(target_frame):
            method = (
                "intersection"
                if intersection.frame_count >= min_frames
                else "intersection_too_short"
            )
            return CombinedScene(intersection, method, py_interval, transnet_interval)

    candidates = []
    if py_contains:
        candidates.append(("pyscenedetect", py_interval))
    if transnet_contains:
        candidates.append(("transnetv2", transnet_interval))
    candidates.sort(key=lambda item: item[1].frame_count)
    for method, interval in candidates:
        if interval.contains(target_frame) and interval.frame_count >= min_frames:
            return CombinedScene(interval, method, py_interval, transnet_interval)
    if candidates:
        method, interval = candidates[0]
        return CombinedScene(interval, f"{method}_too_short", py_interval, transnet_interval)

    union = SceneInterval(
        min(py_interval.start_frame, transnet_interval.start_frame),
        max(py_interval.end_frame, transnet_interval.end_frame),
    )
    if union.contains(target_frame) and union.frame_count >= min_frames:
        return CombinedScene(union, "union", py_interval, transnet_interval)

    return CombinedScene(full, "full_video", py_interval, transnet_interval)


def combine_detector_scenes(
    *,
    pyscenedetect_scenes: list[SceneInterval],
    transnetv2_scenes: list[SceneInterval],
    detector_mode: str,
    target_frame: int,
    total_frames: int,
    min_frames: int,
) -> CombinedScene:
    full = SceneInterval(0, total_frames)
    py_interval = scene_containing(pyscenedetect_scenes, target_frame, total_frames)
    transnet_interval = scene_containing(transnetv2_scenes, target_frame, total_frames)
    if detector_mode == "pyscenedetect":
        return CombinedScene(py_interval, "pyscenedetect", py_interval, full)
    if detector_mode == "transnetv2":
        return CombinedScene(transnet_interval, "transnetv2", full, transnet_interval)
    return combine_scene_intervals(
        pyscenedetect_scenes,
        transnetv2_scenes,
        target_frame=target_frame,
        total_frames=total_frames,
        min_frames=min_frames,
    )


def scene_containing(
    scenes: list[SceneInterval],
    target_frame: int,
    total_frames: int,
) -> SceneInterval:
    if not scenes:
        return SceneInterval(0, total_frames)
    for scene in scenes:
        clamped = scene.clamp(total_frames)
        if clamped.contains(target_frame):
            return clamped
    return min(scenes, key=lambda scene: min(abs(target_frame - scene.start_frame), abs(target_frame - scene.end_frame))).clamp(
        total_frames
    )


def plan_ltx_clip(
    interval: SceneInterval,
    *,
    target_frame: int,
    total_frames: int,
    min_frames: int,
    max_frames: int,
    detector_method: str,
) -> ClipPlan | None:
    clamped = interval.clamp(total_frames)
    frame_count = best_valid_ltx_frame_count(
        available_frames=clamped.frame_count,
        min_frames=min_frames,
        max_frames=max_frames,
    )
    if frame_count is None:
        return None

    half = frame_count // 2
    min_start = clamped.start_frame
    max_start = clamped.end_frame - frame_count
    start = min(max(target_frame - half, min_start), max_start)
    return ClipPlan(
        start_frame=start,
        frame_count=frame_count,
        detector_interval=clamped,
        detector_method=detector_method,
        target_frame=target_frame,
    )


def valid_ltx_frame_counts(*, min_frames: int = 9, max_frames: int = 81) -> list[int]:
    max_frames = min(max_frames, 81)
    return [frames for frames in range(1, max_frames + 1) if frames % 8 == 1 and frames >= min_frames]


def best_valid_ltx_frame_count(
    *,
    available_frames: int,
    min_frames: int = 9,
    max_frames: int = 81,
) -> int | None:
    counts = valid_ltx_frame_counts(min_frames=min_frames, max_frames=max_frames)
    valid = [count for count in counts if count <= available_frames]
    return max(valid) if valid else None


def is_valid_ltx_frame_count(frame_count: int, *, min_frames: int = 9, max_frames: int = 81) -> bool:
    return frame_count in set(valid_ltx_frame_counts(min_frames=min_frames, max_frames=max_frames))


def build_extract_ltx_clip_command(
    source_path: Path,
    output_path: Path,
    start_frame: int,
    frame_count: int,
) -> list[str]:
    end_frame = start_frame + frame_count
    return [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source_path),
        "-vf",
        f"trim=start_frame={start_frame}:end_frame={end_frame},setpts=PTS-STARTPTS",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]


def build_detector_window_command(
    source_path: Path,
    output_path: Path,
    *,
    start_frame: int,
    end_frame: int,
    max_edge: int,
) -> list[str]:
    return [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source_path),
        "-vf",
        (
            f"trim=start_frame={start_frame}:end_frame={end_frame},"
            "setpts=PTS-STARTPTS,"
            "scale="
            f"'if(gte(iw,ih),{max_edge},-2)':"
            f"'if(gte(iw,ih),-2,{max_edge})'"
        ),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "28",
        "-pix_fmt",
        "yuv420p",
        str(output_path),
    ]


def render_detector_window(
    source_path: Path,
    cache_dir: Path,
    *,
    target_frame: int,
    total_frames: int,
    fps: float,
    window_seconds: float,
    max_edge: int,
) -> DetectorWindow:
    if fps <= 0:
        raise MediaError(f"cannot render detector window without a positive fps for {source_path}")
    if window_seconds <= 0:
        source_start_frame = 0
        source_end_frame = total_frames
    else:
        half_window_frames = max(1, int(round((window_seconds * fps) / 2)))
        source_start_frame = max(0, target_frame - half_window_frames)
        source_end_frame = min(total_frames, target_frame + half_window_frames + 1)
    source_end_frame = max(source_start_frame + 1, source_end_frame)

    cache_dir.mkdir(parents=True, exist_ok=True)
    output_path = (
        cache_dir
        / (
            f"{_safe_stem(source_path.stem)}_f{source_start_frame}_{source_end_frame}"
            f"_e{max_edge}_accurate.mp4"
        )
    )
    if not output_path.exists() or output_path.stat().st_size == 0:
        command = build_detector_window_command(
            source_path,
            output_path,
            start_frame=source_start_frame,
            end_frame=source_end_frame,
            max_edge=max_edge,
        )
        result = subprocess.run(command, check=False, capture_output=True, text=True)
        if result.returncode != 0:
            raise MediaError(f"ffmpeg failed to render detector window: {result.stderr.strip()}")

    actual_frames = count_video_frames(
        output_path,
        fps,
        (source_end_frame - source_start_frame) / fps,
        exact=True,
    )
    return DetectorWindow(
        path=output_path,
        source_start_frame=source_start_frame,
        source_end_frame=min(total_frames, source_start_frame + actual_frames),
        frame_count=actual_frames,
    )


def extract_ltx_clip(source_path: Path, output_path: Path, start_frame: int, frame_count: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = build_extract_ltx_clip_command(source_path, output_path, start_frame, frame_count)
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise MediaError(f"ffmpeg failed to extract clip: {result.stderr.strip()}")


def count_video_frames(
    video_path: Path,
    fps: float | None = None,
    duration_seconds: float | None = None,
    *,
    exact: bool = False,
) -> int:
    require_ffmpeg()
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
    ]
    if exact:
        command.append("-count_frames")
    command.extend(
        [
            "-show_entries",
            "stream=nb_read_frames,nb_frames",
            "-of",
            "json",
            str(video_path),
        ]
    )
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode == 0:
        payload = json.loads(result.stdout)
        streams = payload.get("streams") or []
        if streams:
            stream = streams[0]
            for key in ("nb_read_frames", "nb_frames"):
                value = stream.get(key)
                if value and str(value).upper() != "N/A":
                    return int(value)
    if fps and duration_seconds:
        return max(0, int(round(fps * duration_seconds)))
    raise MediaError(f"could not count frames in {video_path}")


def _expanded_thresholds(
    threshold: float,
    multipliers: Sequence[float],
    *,
    min_value: float,
    max_value: float | None = None,
) -> tuple[float, ...]:
    values = []
    seen = set()
    for multiplier in multipliers:
        value = threshold * multiplier
        value = max(min_value, value)
        if max_value is not None:
            value = min(max_value, value)
        key = round(value, 6)
        if key not in seen:
            values.append(value)
            seen.add(key)
    return tuple(sorted(values))


def _merge_scene_segmentations(
    segmentations: Sequence[Sequence[SceneInterval]],
    total_frames: int,
) -> list[SceneInterval]:
    boundaries = {0, total_frames}
    for intervals in segmentations:
        for interval in intervals:
            clamped = interval.clamp(total_frames)
            if clamped.frame_count > 0:
                boundaries.add(clamped.start_frame)
                boundaries.add(clamped.end_frame)

    sorted_boundaries = sorted(boundaries)
    merged = [
        SceneInterval(start_frame, end_frame)
        for start_frame, end_frame in zip(sorted_boundaries, sorted_boundaries[1:])
        if end_frame > start_frame
    ]
    return _normalize_intervals(merged, total_frames)


def _normalize_intervals(intervals: list[SceneInterval], total_frames: int) -> list[SceneInterval]:
    normalized = [
        interval.clamp(total_frames)
        for interval in intervals
        if interval.clamp(total_frames).frame_count > 0
    ]
    if not normalized:
        return [SceneInterval(0, total_frames)]
    normalized.sort(key=lambda interval: interval.start_frame)
    return normalized


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _safe_stem(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "post"


def _int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
