from __future__ import annotations

from vibecaptioner.schema import ClipMetadata, SceneDescription


SCENE_SYSTEM_PROMPT = """You are a precise video captioning analyst.
Describe only what is visible or audible in the supplied clip. Do not invent names,
relationships, brands, locations, dialogue, or intent. Use uncertainties when evidence
is weak. Return only valid JSON matching the provided schema."""

CAPTION_SYSTEM_PROMPT = """You write training captions for LTX-style video generation.
Return one detailed natural-language paragraph. Do not use bullets, markdown, JSON, or
unsupported names. Prefer concrete visual, action, camera, environment, and audio details."""


def metadata_context(metadata: ClipMetadata) -> str:
    return (
        f"Filename: {metadata.filename}\n"
        f"Duration: {metadata.duration_seconds:.3f} seconds\n"
        f"Resolution: {metadata.width}x{metadata.height}\n"
        f"Source FPS: {metadata.fps:.3f}\n"
    )


def draft_prompt(metadata: ClipMetadata) -> str:
    return f"""Create the first structured scene JSON for this short video clip.

Use the high-resolution sparse-frame view to identify subjects, objects, environment,
camera framing, visual style, and the broad timeline. Keep IDs stable and descriptive,
such as "subject_1" or "object_1". Fill every top-level field, including the anime
section when animation-specific terminology is visible. Use concrete terms such as
smears, holds, mouth flaps, impact frames, speed lines, limited animation, effects
animation, or compositing tricks only when supported by the clip.

Clip metadata:
{metadata_context(metadata)}
"""


def refine_prompt(metadata: ClipMetadata, scene: SceneDescription) -> str:
    return f"""Refine the current structured scene JSON using the motion-focused clip view.

Prioritize temporal order, gestures, interactions, object motion, camera movement,
animation timing, and anything the sparse-frame pass may have missed. Refine the anime
section with supported terminology for smears, holds, mouth flaps, impact frames, speed
lines, effects animation, limited animation, and timing. Preserve correct details,
remove details that are not supported, and keep stable entity IDs when possible.

Clip metadata:
{metadata_context(metadata)}

Current JSON:
{scene.model_dump_json(indent=2)}
"""


def verification_prompt(metadata: ClipMetadata, scene: SceneDescription) -> str:
    return f"""Verify whether the structured scene JSON is factually supported by the video.

Return a verification JSON with:
- score from 0.0 to 1.0 for overall factual support
- concrete issues
- missing evidence
- hallucinations
- recommendations
- final_status: "verified", "needs_escalation", or "not_captionable"

Use "needs_escalation" when more visual detail could probably fix the JSON. Use
"not_captionable" only when the clip is too ambiguous, corrupt, or unsupported.

Clip metadata:
{metadata_context(metadata)}

Scene JSON to verify:
{scene.model_dump_json(indent=2)}
"""


def escalated_refine_prompt(metadata: ClipMetadata, scene: SceneDescription) -> str:
    return f"""The previous verification score was too low. Rebuild and refine the structured
scene JSON using this higher-detail media view.

Keep only details that are supported by the video. If a detail is uncertain, put it in
uncertainties instead of stating it as fact. Re-check the anime section for visible
animation terminology such as smears, holds, mouth flaps, impact frames, speed lines,
limited animation, effects animation, compositing tricks, and timing.

Clip metadata:
{metadata_context(metadata)}

Current JSON:
{scene.model_dump_json(indent=2)}
"""


def caption_prompt(scene: SceneDescription) -> str:
    return f"""Rewrite this verified structured scene JSON into one detailed caption paragraph
for an LTX video dataset.

Requirements:
- One natural-language paragraph only.
- Include concrete subjects, objects, actions, environment, camera/framing/motion, and
  audible content when present.
- Include anime or animation terminology from the structured anime section when present
  and useful, such as smears, holds, mouth flaps, impact frames, speed lines, limited
  animation, effects animation, or timing.
- Avoid unsupported names, brands, relationships, dialogue, and intent.
- Do not mention confidence scores, verification, JSON, fields, or uncertainty mechanics.
- Do not add details that are absent from the JSON.

Structured scene JSON:
{scene.model_dump_json(indent=2)}
"""


def repair_prompt(original_prompt: str, error: str, raw_response: str | None) -> str:
    raw = raw_response or "<unavailable>"
    return f"""{original_prompt}

The previous response could not be parsed or validated:
{error}

Previous response:
{raw}

Return a corrected JSON object only. Do not include markdown or explanation.
"""
