from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

from vibecaptioner.backends import BackendError, make_backend
from vibecaptioner.dedupe import DedupeConfig, DedupeRunner
from vibecaptioner.motion_filter import (
    MotionPreviewConfig,
    MotionPreviewRunner,
    MotionPruneConfig,
    MotionPruneRunner,
)
from vibecaptioner.pipeline import CaptionPipeline, PipelineConfig
from vibecaptioner.sakuga import SakugaClient, SakugaClipCollector, SakugaCollectorConfig


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vibecaptioner",
        description="Caption short MP4 clips with a long-lived external VLM server.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    caption = subparsers.add_parser("caption", help="Caption a folder or single MP4 clip.")
    caption.add_argument("clips_dir", type=Path)
    caption.add_argument("--model", required=True)
    caption.add_argument("--backend", choices=["vllm", "ollama"], default="vllm")
    caption.add_argument("--base-url")
    caption.add_argument("--output-dir", type=Path, default=Path("captions"))
    caption.add_argument("--recursive", action="store_true")
    caption.add_argument("--overwrite", action="store_true")
    caption.add_argument("--verify-threshold", type=float, default=0.75)
    caption.add_argument("--draft-fps", type=float, default=1)
    caption.add_argument("--draft-max-edge", type=int, default=1024)
    caption.add_argument("--motion-fps", type=float, default=12)
    caption.add_argument("--motion-size", type=int, default=128)
    caption.add_argument("--escalate-fps", type=float, default=8)
    caption.add_argument("--escalate-max-edge", type=int, default=768)
    caption.add_argument("--max-frames", type=int, default=96)
    caption.set_defaults(func=run_caption)

    warmup = subparsers.add_parser("warmup", help="Verify the server and keep the model loaded.")
    warmup.add_argument("--model", required=True)
    warmup.add_argument("--backend", choices=["vllm", "ollama"], default="vllm")
    warmup.add_argument("--base-url")
    warmup.set_defaults(func=run_warmup)

    serve = subparsers.add_parser("serve-vllm", help="Convenience wrapper for vLLM serving.")
    serve.add_argument("--model", required=True)
    serve.add_argument("--port", type=int, default=8001)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--trust-remote-code", action="store_true")
    serve.add_argument("--extra-arg", action="append", default=[])
    serve.set_defaults(func=run_serve_vllm)

    sakuga = subparsers.add_parser(
        "collect-sakuga",
        help="Download Sakugabooru videos and cut LTX-valid scene clips.",
    )
    sakuga.add_argument("query", nargs="+", help="Sakugabooru tag query, e.g. 'animated effects'.")
    sakuga.add_argument("--count", type=int, required=True)
    sakuga.add_argument("--output-dir", type=Path, required=True)
    sakuga.add_argument("--page-limit", type=int, default=100)
    sakuga.add_argument("--max-pages", type=int, default=50)
    sakuga.add_argument("--start-page", type=int, default=1)
    sakuga.add_argument("--seed", type=int)
    sakuga.add_argument("--ratings", help="Comma-separated ratings to keep, e.g. s,q.")
    sakuga.add_argument("--min-frames", type=int, default=9)
    sakuga.add_argument("--max-frames", type=int, default=81)
    sakuga.add_argument("--timestamp-attempts", type=int, default=5)
    sakuga.add_argument(
        "--detector-window-seconds",
        type=float,
        default=12.0,
        help="Seconds of low-res video around each random timestamp to run scene detectors on.",
    )
    sakuga.add_argument(
        "--detector-max-edge",
        type=int,
        default=480,
        help="Max edge for the low-res detector window.",
    )
    sakuga.add_argument("--pyscenedetect-threshold", type=float, default=27.0)
    sakuga.add_argument("--transnetv2-threshold", type=float, default=0.5)
    sakuga.add_argument(
        "--detectors",
        default="both",
        choices=["both", "pyscenedetect", "transnetv2"],
        help="Use both detectors or one detector for faster debugging/collection.",
    )
    sakuga.add_argument(
        "--transnetv2-device",
        default="cuda",
        choices=["auto", "cuda", "cpu", "mps"],
        help="Device to run TransNetV2 on. Default is cuda.",
    )
    sakuga.add_argument("--discard-downloads", action="store_true")
    sakuga.add_argument("--quiet", action="store_true")
    sakuga.set_defaults(func=run_collect_sakuga)

    dedupe = subparsers.add_parser(
        "dedupe-clips",
        help="Move near-duplicate anime clips out of a collected folder while preserving diversity.",
    )
    dedupe.add_argument("clips_dir", type=Path)
    dedupe.add_argument("--keep-ratio", type=float, default=0.7)
    dedupe.add_argument("--recursive", action="store_true")
    dedupe.add_argument("--rejected-dir", type=Path)
    dedupe.add_argument("--manifest", dest="manifest_path", type=Path)
    dedupe.add_argument("--cache-dir", type=Path)
    dedupe.add_argument("--sample-frames", type=int, default=8)
    dedupe.add_argument("--model-batch-size", type=int, default=32)
    dedupe.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    dedupe.add_argument("--seed", type=int)
    dedupe.add_argument("--force-recompute", action="store_true")
    dedupe.add_argument("--dry-run", action="store_true")
    dedupe.add_argument("--quiet", action="store_true")
    dedupe.set_defaults(func=run_dedupe_clips)

    preview_motion = subparsers.add_parser(
        "preview-motion-filter",
        help="Copy examples that motion thresholds would reject without pruning source clips.",
    )
    preview_motion.add_argument("clips_dir", type=Path)
    add_motion_filter_args(preview_motion)
    preview_motion.add_argument("--output-dir", type=Path)
    preview_motion.add_argument("--examples-per-group", type=int, default=24)
    preview_motion.set_defaults(func=run_preview_motion_filter)

    prune_motion = subparsers.add_parser(
        "prune-motion-filter",
        help="Move clips rejected by explicit motion thresholds into a rejected folder.",
    )
    prune_motion.add_argument("clips_dir", type=Path)
    add_motion_filter_args(prune_motion)
    prune_motion.add_argument("--rejected-dir", type=Path)
    prune_motion.set_defaults(func=run_prune_motion_filter)

    return parser


def add_motion_filter_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--low-threshold", type=float)
    parser.add_argument("--high-threshold", type=float)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--sample-frames", type=int, default=8)
    parser.add_argument("--force-recompute", action="store_true")
    parser.add_argument("--quiet", action="store_true")


def run_caption(args: argparse.Namespace) -> None:
    backend = make_backend(args.backend, args.model, args.base_url)
    config = PipelineConfig(
        clips_dir=args.clips_dir,
        output_dir=args.output_dir,
        recursive=args.recursive,
        overwrite=args.overwrite,
        verify_threshold=args.verify_threshold,
        draft_fps=args.draft_fps,
        draft_max_edge=args.draft_max_edge,
        motion_fps=args.motion_fps,
        motion_size=args.motion_size,
        escalate_fps=args.escalate_fps,
        escalate_max_edge=args.escalate_max_edge,
        max_frames=args.max_frames,
    )
    result = CaptionPipeline(backend, config).run()
    print(
        "captioning complete: "
        f"{result.succeeded} captioned, {result.skipped} skipped, {result.failed} failed"
    )
    print(f"dataset: {result.dataset_path}")
    print(f"failures: {result.failures_path}")


def run_warmup(args: argparse.Namespace) -> None:
    backend = make_backend(args.backend, args.model, args.base_url)
    try:
        backend.warmup()
    except BackendError:
        raise
    print(f"model warmup succeeded for {args.backend}:{args.model}")


def run_serve_vllm(args: argparse.Namespace) -> None:
    if importlib.util.find_spec("vllm") is None:
        raise RuntimeError(
            "vLLM is not installed in this Python environment. Install the server extra with "
            "`uv sync --extra vllm`, or add it to your current install command: "
            "`uv sync --extra collector --extra dev --extra vllm`."
        )

    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        args.model,
        "--host",
        args.host,
        "--port",
        str(args.port),
    ]
    if args.trust_remote_code:
        command.append("--trust-remote-code")
    command.extend(args.extra_arg)
    subprocess.run(command, check=True)


def run_collect_sakuga(args: argparse.Namespace) -> None:
    ratings = None
    if args.ratings:
        ratings = {rating.strip() for rating in args.ratings.split(",") if rating.strip()}
    config = SakugaCollectorConfig(
        query=" ".join(args.query),
        count=args.count,
        output_dir=args.output_dir,
        page_limit=args.page_limit,
        max_pages=args.max_pages,
        start_page=args.start_page,
        seed=args.seed,
        ratings=ratings,
        min_frames=args.min_frames,
        max_frames=args.max_frames,
        timestamp_attempts=args.timestamp_attempts,
        detector_window_seconds=args.detector_window_seconds,
        detector_max_edge=args.detector_max_edge,
        pyscenedetect_threshold=args.pyscenedetect_threshold,
        transnetv2_threshold=args.transnetv2_threshold,
        transnetv2_device=args.transnetv2_device,
        detectors=args.detectors,
        discard_downloads=args.discard_downloads,
        quiet=args.quiet,
    )
    result = SakugaClipCollector(config, client=SakugaClient()).run()
    print(f"collected {len(result.collected)} clips")
    print(f"metadata: {result.metadata_path}")
    print(f"rejected: {result.rejected_path}")


def run_dedupe_clips(args: argparse.Namespace) -> None:
    config = DedupeConfig(
        clips_dir=args.clips_dir,
        keep_ratio=args.keep_ratio,
        recursive=args.recursive,
        rejected_dir=args.rejected_dir,
        manifest_path=args.manifest_path,
        cache_dir=args.cache_dir,
        sample_frames=args.sample_frames,
        model_batch_size=args.model_batch_size,
        device=args.device,
        seed=args.seed,
        force_recompute=args.force_recompute,
        dry_run=args.dry_run,
        quiet=args.quiet,
    )
    result = DedupeRunner(config).run()
    if not args.quiet:
        action = "would reject" if result.dry_run else "rejected"
        print(
            "dedupe complete: "
            f"{len(result.kept)} kept, {len(result.rejected)} {action} "
            f"from {result.total} clips"
        )
        print(f"manifest: {result.manifest_path}")
        print(f"rejected dir: {result.rejected_dir}")


def run_preview_motion_filter(args: argparse.Namespace) -> None:
    config = MotionPreviewConfig(
        clips_dir=args.clips_dir,
        low_threshold=args.low_threshold,
        high_threshold=args.high_threshold,
        recursive=args.recursive,
        cache_dir=args.cache_dir,
        sample_frames=args.sample_frames,
        force_recompute=args.force_recompute,
        quiet=args.quiet,
        output_dir=args.output_dir,
        examples_per_group=args.examples_per_group,
    )
    result = MotionPreviewRunner(config).run()
    if not args.quiet:
        print(
            "motion preview complete: "
            f"{result.rejected} would be rejected from {result.total} clips; "
            f"{result.copied} examples copied"
        )
        print(f"preview dir: {result.output_dir}")
        print(f"manifest: {result.manifest_path}")
        print(f"scores: {result.scores_path}")


def run_prune_motion_filter(args: argparse.Namespace) -> None:
    config = MotionPruneConfig(
        clips_dir=args.clips_dir,
        low_threshold=args.low_threshold,
        high_threshold=args.high_threshold,
        recursive=args.recursive,
        cache_dir=args.cache_dir,
        sample_frames=args.sample_frames,
        force_recompute=args.force_recompute,
        quiet=args.quiet,
        rejected_dir=args.rejected_dir,
    )
    result = MotionPruneRunner(config).run()
    if not args.quiet:
        print(
            "motion pruning complete: "
            f"{result.kept} kept, {result.rejected} moved from {result.total} clips"
        )
        print(f"rejected dir: {result.output_dir}")
        print(f"manifest: {result.manifest_path}")
        print(f"scores: {result.scores_path}")


if __name__ == "__main__":
    main()
