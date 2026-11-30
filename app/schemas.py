"""Validated API request and response models."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.config import settings


class GuardRequest(BaseModel):
    """A prompt to classify and an optional block-threshold override."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1, max_length=20_000)
    threshold: float = Field(
        default=settings.threshold,
        ge=0.30,
        lt=1.0,
        validate_default=True,
    )

    @field_validator("prompt")
    @classmethod
    def prompt_must_contain_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("prompt must contain non-whitespace characters")
        return cleaned


class GuardResponse(BaseModel):
    """Classification result and measured inference latency."""

    is_safe: bool
    action: Literal["ALLOW", "FLAG", "BLOCK"]
    injection_probability: float = Field(ge=0.0, le=1.0)
    latency_ms: float = Field(ge=0.0)


class HealthResponse(BaseModel):
    """Readiness and active inference backend information."""

    status: Literal["ok"]
    backend: str
    model: str
