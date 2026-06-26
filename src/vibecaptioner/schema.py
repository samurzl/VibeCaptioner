from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class ClipMetadata(StrictModel):
    filename: str
    path: str
    duration_seconds: float = Field(ge=0)
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    fps: float = Field(ge=0)


class Subject(StrictModel):
    id: str
    role: str = ""
    name: str | None = None
    visual_description: str = ""
    clothing_or_appearance: str = ""
    actions: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0, le=1)


class ObjectEntity(StrictModel):
    id: str
    name: str = ""
    description: str = ""
    location: str = ""
    relevance: str = ""
    confidence: float = Field(default=0.5, ge=0, le=1)


class EnvironmentDescription(StrictModel):
    setting: str = ""
    lighting: str = ""
    weather_or_time_cues: str = ""
    background: str = ""
    mood: str = ""


class CameraDescription(StrictModel):
    framing: str = ""
    angle: str = ""
    movement: str = ""
    focus: str = ""
    composition: str = ""


class AnimeTerminologyDescription(StrictModel):
    animation_style: str = ""
    techniques: list[str] = Field(default_factory=list)
    smears: list[str] = Field(default_factory=list)
    holds: list[str] = Field(default_factory=list)
    mouth_flaps: list[str] = Field(default_factory=list)
    impact_frames: list[str] = Field(default_factory=list)
    speed_lines: list[str] = Field(default_factory=list)
    effects_animation: list[str] = Field(default_factory=list)
    limited_animation: list[str] = Field(default_factory=list)
    compositing_or_camera_tricks: list[str] = Field(default_factory=list)
    timing_notes: str = ""
    confidence: float = Field(default=0.5, ge=0, le=1)


class TimelineEvent(StrictModel):
    start_seconds: float = Field(default=0, ge=0)
    end_seconds: float = Field(default=0, ge=0)
    participants: list[str] = Field(default_factory=list)
    action: str = ""
    confidence: float = Field(default=0.5, ge=0, le=1)

    @field_validator("end_seconds")
    @classmethod
    def end_must_not_be_negative(cls, value: float) -> float:
        return value


class AudioDescription(StrictModel):
    speech: str = ""
    music: str = ""
    ambient: str = ""
    notable_sounds: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0, le=1)


FinalStatus = Literal["unverified", "verified", "needs_escalation", "not_captionable"]


class VerificationReport(StrictModel):
    score: float = Field(default=0, ge=0, le=1)
    issues: list[str] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    hallucinations: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    final_status: FinalStatus = "unverified"


class SceneDescription(StrictModel):
    metadata: ClipMetadata
    subjects: list[Subject] = Field(default_factory=list)
    objects: list[ObjectEntity] = Field(default_factory=list)
    environment: EnvironmentDescription = Field(default_factory=EnvironmentDescription)
    camera: CameraDescription = Field(default_factory=CameraDescription)
    anime: AnimeTerminologyDescription = Field(default_factory=AnimeTerminologyDescription)
    timeline: list[TimelineEvent] = Field(default_factory=list)
    audio: AudioDescription = Field(default_factory=AudioDescription)
    uncertainties: list[str] = Field(default_factory=list)
    verification: VerificationReport = Field(default_factory=VerificationReport)

    def with_metadata(self, metadata: ClipMetadata) -> "SceneDescription":
        return self.model_copy(update={"metadata": metadata})


class DatasetItem(StrictModel):
    video: str
    caption: str


class FailureRecord(StrictModel):
    video: str
    status: Literal["not_captionable", "error"]
    reason: str
    verification: VerificationReport | None = None
