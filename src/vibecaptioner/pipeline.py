from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from vibecaptioner.backends import BackendResponseError, VLMBackend
from vibecaptioner.media import (
    MediaError,
    MediaViewSpec,
    discover_clips,
    probe_video,
    relative_output_base,
    render_media_view,
)
from vibecaptioner.prompts import (
    caption_prompt,
    draft_prompt,
    escalated_refine_prompt,
    refine_prompt,
    repair_prompt,
    verification_prompt,
)
from vibecaptioner.schema import (
    ClipMetadata,
    DatasetItem,
    FailureRecord,
    SceneDescription,
    VerificationReport,
)


T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class PipelineConfig:
    clips_dir: Path
    output_dir: Path
    recursive: bool = False
    overwrite: bool = False
    verify_threshold: float = 0.75
    draft_fps: float = 1
    draft_max_edge: int = 1024
    motion_fps: float = 12
    motion_size: int = 128
    escalate_fps: float = 8
    escalate_max_edge: int = 768
    max_frames: int = 96
    json_retries: int = 1

    @property
    def cache_dir(self) -> Path:
        return self.output_dir / ".cache"


@dataclass(frozen=True)
class ClipResult:
    video: Path
    status: str
    scene_path: Path | None = None
    caption_path: Path | None = None
    caption: str | None = None
    failure: FailureRecord | None = None


@dataclass(frozen=True)
class PipelineRunResult:
    processed: int
    succeeded: int
    skipped: int
    failed: int
    dataset_path: Path
    failures_path: Path


class CaptionPipeline:
    def __init__(self, backend: VLMBackend, config: PipelineConfig) -> None:
        self.backend = backend
        self.config = config

    def run(self) -> PipelineRunResult:
        clips = discover_clips(self.config.clips_dir, self.config.recursive)
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

        results = [self.process_clip(path) for path in clips]
        dataset = [
            DatasetItem(video=str(result.video.resolve()), caption=result.caption)
            for result in results
            if result.caption
        ]
        failures = [result.failure for result in results if result.failure is not None]

        dataset_path = self.config.output_dir / "dataset.json"
        failures_path = self.config.output_dir / "failures.jsonl"
        _write_json(dataset_path, [item.model_dump() for item in dataset])
        _write_jsonl(failures_path, [failure.model_dump(mode="json") for failure in failures])

        return PipelineRunResult(
            processed=len(results),
            succeeded=sum(1 for result in results if result.status == "captioned"),
            skipped=sum(1 for result in results if result.status == "skipped"),
            failed=sum(1 for result in results if result.failure is not None),
            dataset_path=dataset_path,
            failures_path=failures_path,
        )

    def process_clip(self, clip: Path) -> ClipResult:
        base = relative_output_base(self.config.clips_dir, clip, self.config.output_dir)
        scene_path = base.with_suffix(".scene.json")
        caption_path = base.with_suffix(".txt")

        if not self.config.overwrite and scene_path.exists() and caption_path.exists():
            return ClipResult(
                video=clip,
                status="skipped",
                scene_path=scene_path,
                caption_path=caption_path,
                caption=caption_path.read_text(encoding="utf-8").strip(),
            )

        try:
            metadata = probe_video(clip)
            draft_view = render_media_view(
                clip,
                self.config.cache_dir,
                MediaViewSpec(
                    label="draft",
                    fps=self.config.draft_fps,
                    max_edge=self.config.draft_max_edge,
                    max_frames=self.config.max_frames,
                ),
            )
            scene = self._request_model(
                SceneDescription,
                draft_prompt(metadata),
                draft_view,
            ).with_metadata(metadata)

            motion_view = render_media_view(
                clip,
                self.config.cache_dir,
                MediaViewSpec(
                    label="motion",
                    fps=self.config.motion_fps,
                    size=self.config.motion_size,
                    max_frames=self.config.max_frames,
                ),
            )
            scene = self._request_model(
                SceneDescription,
                refine_prompt(metadata, scene),
                motion_view,
            ).with_metadata(metadata)

            verification = self._request_model(
                VerificationReport,
                verification_prompt(metadata, scene),
                motion_view,
            )
            scene = scene.model_copy(update={"verification": verification})

            if verification.score < self.config.verify_threshold:
                scene, verification = self._run_escalation(clip, metadata, scene)
                if verification.score < self.config.verify_threshold:
                    failure = FailureRecord(
                        video=str(clip.resolve()),
                        status="not_captionable",
                        reason=(
                            "verification score "
                            f"{verification.score:.3f} was below threshold "
                            f"{self.config.verify_threshold:.3f}"
                        ),
                        verification=verification.model_copy(update={"final_status": "not_captionable"}),
                    )
                    return ClipResult(video=clip, status="failed", failure=failure)

            final_verification = scene.verification.model_copy(update={"final_status": "verified"})
            scene = scene.model_copy(update={"verification": final_verification})
            caption = _clean_caption(self.backend.generate_text(caption_prompt(scene), media=None))

            scene_path.parent.mkdir(parents=True, exist_ok=True)
            caption_path.parent.mkdir(parents=True, exist_ok=True)
            _write_json(scene_path, scene.model_dump(mode="json"))
            _write_text(caption_path, caption + "\n")
            return ClipResult(
                video=clip,
                status="captioned",
                scene_path=scene_path,
                caption_path=caption_path,
                caption=caption,
            )
        except Exception as exc:
            failure = FailureRecord(
                video=str(clip.resolve()),
                status="error",
                reason=str(exc),
                verification=None,
            )
            return ClipResult(video=clip, status="failed", failure=failure)

    def _run_escalation(
        self,
        clip: Path,
        metadata: ClipMetadata,
        scene: SceneDescription,
    ) -> tuple[SceneDescription, VerificationReport]:
        escalate_view = render_media_view(
            clip,
            self.config.cache_dir,
            MediaViewSpec(
                label="escalate",
                fps=self.config.escalate_fps,
                max_edge=self.config.escalate_max_edge,
                max_frames=self.config.max_frames,
            ),
        )
        scene = self._request_model(
            SceneDescription,
            escalated_refine_prompt(metadata, scene),
            escalate_view,
        ).with_metadata(metadata)
        verification = self._request_model(
            VerificationReport,
            verification_prompt(metadata, scene),
            escalate_view,
        )
        scene = scene.model_copy(update={"verification": verification})
        return scene, verification

    def _request_model(
        self,
        model_type: type[T],
        prompt: str,
        media: Any,
    ) -> T:
        schema = model_type.model_json_schema()
        current_prompt = prompt
        last_error = ""
        raw_response: str | None = None

        for attempt in range(self.config.json_retries + 1):
            try:
                payload = self.backend.generate_json(current_prompt, media, schema, temperature=0)
                return model_type.model_validate(payload)
            except BackendResponseError as exc:
                last_error = str(exc)
                raw_response = exc.raw_text
            except ValidationError as exc:
                last_error = str(exc)
                raw_response = json.dumps(payload, indent=2) if "payload" in locals() else None
            except MediaError:
                raise

            if attempt < self.config.json_retries:
                current_prompt = repair_prompt(prompt, last_error, raw_response)

        raise ValueError(f"model response failed validation after retries: {last_error}")


def _clean_caption(caption: str) -> str:
    return " ".join(caption.strip().split())


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)

