from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from pydantic import BaseModel, Field

from app.models.enums import EvidenceSource


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _uid() -> str:
    return uuid4().hex[:12]


class Evidence(BaseModel):
    """Layer 3: one piece of provenance backing (or contradicting) a hypothesis."""

    id: str = Field(default_factory=_uid)
    participant_id: str
    scenario_id: str | None = None
    source: EvidenceSource
    content: str
    interpretation: str = ""
    related_hypotheses: list[str] = Field(default_factory=list)
    confidence_delta: float = 0.0
    provenance: str = ""
    timestamp: datetime = Field(default_factory=_now)


class Correction(BaseModel):
    """A participant's correction to the system's interpretation of their answer.

    Per spec section 9, corrections are high-value evidence in their own
    right, distinct from the original response.
    """

    id: str = Field(default_factory=_uid)
    participant_id: str
    hypothesis_key: str
    original_interpretation: str
    participant_correction: str
    timestamp: datetime = Field(default_factory=_now)
