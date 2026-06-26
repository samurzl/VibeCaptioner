from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import httpx
import pytest

from vibecaptioner.cli import build_parser
from vibecaptioner.sakuga import (
    SakugaClient,
    SakugaCollectorConfig,
    SceneInterval,
    best_valid_ltx_frame_count,
    build_extract_ltx_clip_command,
    build_detector_window_command,
    combine_detector_scenes,
    combine_scene_intervals,
    count_video_frames,
    extract_ltx_clip,
    is_valid_ltx_frame_count,
    plan_ltx_clip,
    render_detector_window,
    valid_ltx_frame_counts,
)


def test_sakuga_collector_defaults_transnetv2_device_to_cuda() -> None:
    config = SakugaCollectorConfig(query="animated", count=1, output_dir=Path("clips"))

    assert config.transnetv2_device == "cuda"
    assert config.detector_window_seconds == 12.0
    assert config.detector_max_edge == 480


def test_collect_sakuga_cli_defaults_transnetv2_device_to_cuda(tmp_path: Path) -> None:
    parser = build_parser()

    args = parser.parse_args(
        ["collect-sakuga", "animated", "--count", "1", "--output-dir", str(tmp_path)]
    )

    assert args.transnetv2_device == "cuda"
    assert args.detector_window_seconds == 12.0
    assert args.detector_max_edge == 480


def test_valid_ltx_frame_counts_cap_at_81() -> None:
    assert valid_ltx_frame_counts(min_frames=9, max_frames=200) == [
        9,
        17,
        25,
        33,
        41,
        49,
        57,
        65,
        73,
        81,
    ]
    assert best_valid_ltx_frame_count(available_frames=80, max_frames=81) == 73
    assert is_valid_ltx_frame_count(81)
    assert not is_valid_ltx_frame_count(80)


def test_combine_scene_intervals_prefers_consensus_intersection() -> None:
    combined = combine_scene_intervals(
        [SceneInterval(0, 100)],
        [SceneInterval(40, 80)],
        target_frame=50,
        total_frames=120,
        min_frames=9,
    )
    assert combined.method == "intersection"
    assert combined.interval == SceneInterval(40, 80)


def test_combine_scene_intervals_preserves_too_short_consensus_boundary() -> None:
    combined = combine_scene_intervals(
        [SceneInterval(0, 100)],
        [SceneInterval(48, 52)],
        target_frame=50,
        total_frames=120,
        min_frames=9,
    )
    assert combined.method == "intersection_too_short"
    assert combined.interval == SceneInterval(48, 52)


def test_combine_scene_intervals_can_use_single_detector_when_other_misses_target() -> None:
    combined = combine_scene_intervals(
        [SceneInterval(0, 100)],
        [SceneInterval(108, 120)],
        target_frame=50,
        total_frames=120,
        min_frames=9,
    )
    assert combined.method == "pyscenedetect"
    assert combined.interval == SceneInterval(0, 100)


def test_combine_detector_scenes_can_use_single_detector() -> None:
    combined = combine_detector_scenes(
        pyscenedetect_scenes=[SceneInterval(10, 90)],
        transnetv2_scenes=[SceneInterval(20, 80)],
        detector_mode="pyscenedetect",
        target_frame=50,
        total_frames=100,
        min_frames=9,
    )
    assert combined.method == "pyscenedetect"
    assert combined.interval == SceneInterval(10, 90)


def test_plan_ltx_clip_centers_timestamp_and_uses_largest_valid_count() -> None:
    plan = plan_ltx_clip(
        SceneInterval(0, 120),
        target_frame=70,
        total_frames=120,
        min_frames=9,
        max_frames=81,
        detector_method="intersection",
    )
    assert plan is not None
    assert plan.frame_count == 81
    assert plan.start_frame == 30
    assert plan.end_frame == 111


def test_plan_ltx_clip_returns_none_for_too_short_scene() -> None:
    assert (
        plan_ltx_clip(
            SceneInterval(0, 8),
            target_frame=4,
            total_frames=8,
            min_frames=9,
            max_frames=81,
            detector_method="intersection",
        )
        is None
    )


def test_sakuga_client_filters_to_video_posts() -> None:
    seen_requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        if request.url.params["page"] == "2":
            return httpx.Response(200, json=[])
        return httpx.Response(
            200,
            json=[
                {
                    "id": 1,
                    "tags": "animated test",
                    "file_ext": "mp4",
                    "file_url": "https://example.test/a.mp4",
                    "md5": "abc",
                    "rating": "s",
                },
                {
                    "id": 2,
                    "tags": "still",
                    "file_ext": "jpg",
                    "file_url": "https://example.test/b.jpg",
                    "md5": "def",
                    "rating": "s",
                },
            ],
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler), base_url="https://example.test")
    client = SakugaClient(api_url="https://example.test/post.json", http_client=http_client)

    posts = list(client.iter_posts("animated test", page_limit=200, max_pages=2, ratings={"s"}))
    assert len(posts) == 1
    assert posts[0].file_url == "https://example.test/a.mp4"
    assert seen_requests[0].url.params["limit"] == "100"
    assert seen_requests[0].url.params["tags"] == "animated test"


def test_build_extract_ltx_clip_command_uses_frame_trim() -> None:
    command = build_extract_ltx_clip_command(Path("source.mp4"), Path("out.mp4"), 10, 81)
    assert command[command.index("-vf") + 1] == (
        "trim=start_frame=10:end_frame=91,setpts=PTS-STARTPTS"
    )
    assert command[-1] == "out.mp4"


def test_build_detector_window_command_uses_exact_frame_trim_and_low_res_scale() -> None:
    command = build_detector_window_command(
        Path("source.mp4"),
        Path("window.mp4"),
        start_frame=100,
        end_frame=301,
        max_edge=320,
    )
    assert "-ss" not in command
    assert "-t" not in command
    vf = command[command.index("-vf") + 1]
    assert "trim=start_frame=100:end_frame=301" in vf
    assert "320" in vf
    assert command[command.index("-preset") + 1] == "ultrafast"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe is not installed")
def test_extract_ltx_clip_outputs_exact_valid_frame_count(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    output = tmp_path / "clip.mp4"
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
            "testsrc=size=160x120:rate=25:duration=4",
            "-pix_fmt",
            "yuv420p",
            str(source),
        ],
        check=True,
    )

    extract_ltx_clip(source, output, start_frame=10, frame_count=81)

    assert count_video_frames(output, exact=True) == 81


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe is not installed")
def test_render_detector_window_outputs_short_low_res_clip(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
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
            "testsrc=size=640x360:rate=25:duration=6",
            "-pix_fmt",
            "yuv420p",
            str(source),
        ],
        check=True,
    )

    window = render_detector_window(
        source,
        tmp_path / "windows",
        target_frame=75,
        total_frames=150,
        fps=25,
        window_seconds=2,
        max_edge=160,
    )

    assert window.source_start_frame == 50
    assert window.frame_count <= 60
    assert window.path.exists()
