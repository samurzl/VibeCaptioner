from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from vibecaptioner.schema import ClipMetadata


class MediaError(RuntimeError):
    pass


@dataclass(frozen=True)
class MediaView:
    label: str
    video_path: Path
    frame_paths: tuple[Path, ...]
    fps: float
    max_edge: int | None = None
    size: int | None = None


@dataclass(frozen=True)
class MediaViewSpec:
    label: str
    fps: float
    max_edge: int | None = None
    size: int | None = None
    max_frames: int = 96


def require_ffmpeg() -> None:
    missing = [name for name in ("ffmpeg", "ffprobe") if shutil.which(name) is None]
    if missing:
        raise MediaError(f"missing required executable(s): {', '.join(missing)}")


def discover_clips(root: Path, recursive: bool = False) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix.lower() == ".mp4" else []
    pattern = "**/*.mp4" if recursive else "*.mp4"
    return sorted(path for path in root.glob(pattern) if path.is_file())


def relative_output_base(clips_root: Path, clip_path: Path, output_dir: Path) -> Path:
    if clips_root.is_file():
        relative = Path(clip_path.name)
    else:
        try:
            relative = clip_path.relative_to(clips_root)
        except ValueError:
            relative = Path(clip_path.name)
    return output_dir / relative.with_suffix("")


def probe_video(path: Path) -> ClipMetadata:
    require_ffmpeg()
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,avg_frame_rate,duration",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise MediaError(f"ffprobe failed for {path}: {result.stderr.strip()}")

    payload = json.loads(result.stdout)
    streams = payload.get("streams") or []
    if not streams:
        raise MediaError(f"no video stream found in {path}")
    stream = streams[0]
    duration = _float_or_none(stream.get("duration")) or _float_or_none(
        (payload.get("format") or {}).get("duration")
    )
    if duration is None:
        duration = 0.0

    return ClipMetadata(
        filename=path.name,
        path=str(path.resolve()),
        duration_seconds=duration,
        width=int(stream["width"]),
        height=int(stream["height"]),
        fps=_parse_fps(stream.get("avg_frame_rate") or stream.get("r_frame_rate")),
    )


def render_media_view(source: Path, cache_dir: Path, spec: MediaViewSpec) -> MediaView:
    require_ffmpeg()
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _cache_key(source, spec)
    view_dir = cache_dir / key
    frames_dir = view_dir / "frames"
    video_path = view_dir / f"{source.stem}.{spec.label}.mp4"
    done_marker = view_dir / ".done"

    if not done_marker.exists():
        if view_dir.exists():
            shutil.rmtree(view_dir)
        frames_dir.mkdir(parents=True, exist_ok=True)
        command = build_video_view_command(source, video_path, spec)
        _run(command, f"failed to render {spec.label} media view for {source}")
        frame_command = build_frame_extract_command(video_path, frames_dir, spec.max_frames)
        _run(frame_command, f"failed to extract frames from {video_path}")
        done_marker.write_text("ok\n", encoding="utf-8")

    frame_paths = tuple(sorted(frames_dir.glob("frame_*.jpg")))
    if not video_path.exists() or not frame_paths:
        raise MediaError(f"media view cache is incomplete for {source}")
    return MediaView(
        label=spec.label,
        video_path=video_path,
        frame_paths=frame_paths,
        fps=spec.fps,
        max_edge=spec.max_edge,
        size=spec.size,
    )


def build_video_view_command(source: Path, output: Path, spec: MediaViewSpec) -> list[str]:
    filters = [f"fps={_format_fps(spec.fps)}"]
    if spec.size is not None:
        size = int(spec.size)
        filters.append(
            "scale="
            f"{size}:{size}:force_original_aspect_ratio=decrease,"
            f"pad={size}:{size}:(ow-iw)/2:(oh-ih)/2"
        )
    elif spec.max_edge is not None:
        edge = int(spec.max_edge)
        filters.append(
            "scale="
            f"'if(gte(iw,ih),{edge},-2)':"
            f"'if(gte(iw,ih),-2,{edge})'"
        )

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-vf",
        ",".join(filters),
        "-frames:v",
        str(spec.max_frames),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        str(output),
    ]
    return command


def build_frame_extract_command(video_path: Path, frames_dir: Path, max_frames: int) -> list[str]:
    return [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_path),
        "-frames:v",
        str(max_frames),
        "-q:v",
        "2",
        str(frames_dir / "frame_%04d.jpg"),
    ]


def _run(command: list[str], error_prefix: str) -> None:
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise MediaError(f"{error_prefix}: {result.stderr.strip()}")


def _cache_key(source: Path, spec: MediaViewSpec) -> str:
    stat = source.stat()
    payload = "|".join(
        [
            str(source.resolve()),
            str(stat.st_mtime_ns),
            str(stat.st_size),
            spec.label,
            _format_fps(spec.fps),
            str(spec.max_edge),
            str(spec.size),
            str(spec.max_frames),
        ]
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:20]


def _parse_fps(value: str | None) -> float:
    if not value or value == "0/0":
        return 0.0
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError):
        return 0.0


def _format_fps(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _float_or_none(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

