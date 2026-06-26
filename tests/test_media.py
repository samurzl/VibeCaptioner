from __future__ import annotations

from pathlib import Path

from vibecaptioner.media import (
    MediaViewSpec,
    build_frame_extract_command,
    build_video_view_command,
    discover_clips,
    relative_output_base,
)


def test_discover_clips_non_recursive(tmp_path: Path) -> None:
    (tmp_path / "a.mp4").write_text("", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "b.mp4").write_text("", encoding="utf-8")
    assert discover_clips(tmp_path, recursive=False) == [tmp_path / "a.mp4"]
    assert discover_clips(tmp_path, recursive=True) == [tmp_path / "a.mp4", nested / "b.mp4"]


def test_relative_output_base_mirrors_tree(tmp_path: Path) -> None:
    root = tmp_path / "clips"
    clip = root / "nested" / "clip.mp4"
    output = tmp_path / "captions"
    assert relative_output_base(root, clip, output) == output / "nested" / "clip"


def test_build_video_view_command_for_max_edge() -> None:
    command = build_video_view_command(
        Path("in.mp4"),
        Path("out.mp4"),
        MediaViewSpec(label="draft", fps=1, max_edge=1024, max_frames=96),
    )
    assert "-vf" in command
    assert "fps=1" in command[command.index("-vf") + 1]
    assert "1024" in command[command.index("-vf") + 1]
    assert "-frames:v" in command
    assert command[-1] == "out.mp4"


def test_build_video_view_command_for_square_motion() -> None:
    command = build_video_view_command(
        Path("in.mp4"),
        Path("out.mp4"),
        MediaViewSpec(label="motion", fps=12, size=128, max_frames=10),
    )
    filter_arg = command[command.index("-vf") + 1]
    assert "fps=12" in filter_arg
    assert "pad=128:128" in filter_arg


def test_build_frame_extract_command() -> None:
    command = build_frame_extract_command(Path("view.mp4"), Path("frames"), 5)
    assert "-frames:v" in command
    assert "5" in command
    assert command[-1] == "frames/frame_%04d.jpg"

