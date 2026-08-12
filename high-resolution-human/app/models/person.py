from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from pydantic import BaseModel, Field

from app.models.enums import Domain, HypothesisStatus


def _now() -> datetime:
    # Naive UTC (no tzinfo): SQLite's default DATETIME type round-trips
    # naive datetimes cleanly but mishandles the "+00:00" offset suffix
    # produced by tz-aware isoformat(), so the whole app standardizes on
    # naive-but-always-UTC timestamps.
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _uid() -> str:
    return uuid4().hex[:12]


class Participant(BaseModel):
    """A single research participant.

    ``is_self_reported`` distinguishes "this participant's own Digital Twin"
    from "someone else's model of this participant" (see docs/ethics_privacy.md,
    Consent). Milestone 1 only supports self-reported participants; the field
    is carried now so DyadSim-era "Person A's model of Person B" labeling
    (spec section 35) does not require a schema migration later.
    """

    id: str = Field(default_factory=_uid)
    label: str
    is_self_reported: bool = True
    created_at: datetime = Field(default_factory=_now)
    life_context: str = ""
    notes: str = ""


class LatentHypothesis(BaseModel):
    """One inspectable, uncertain belief about a participant.

    ``value`` always leads with the canonical token ``"high "`` or ``"low "``
    followed by a human-readable description, e.g. ``"high prioritizes
    independent action..."``. This keeps hypotheses simultaneously
    human-readable (per spec section 33's explainability requirement) and
    machine-parseable by the deterministic MockLLM (see app/llm/mock_provider.py).
    A real LLM provider is not bound by this convention for non-core
    hypotheses it discovers on its own.
    """

    key: str
    value: str
    confidence: float = Field(ge=0.0, le=1.0)
    supporting_evidence: list[str] = Field(default_factory=list)
    contradicting_evidence: list[str] = Field(default_factory=list)
    contexts_observed: list[Domain] = Field(default_factory=list)
    contexts_untested: list[Domain] = Field(default_factory=list)
    provenance: str = ""
    status: HypothesisStatus = HypothesisStatus.ACTIVE
    timestamp: datetime = Field(default_factory=_now)


class PersonModel(BaseModel):
    """Layer 2: structured, persistent latent state for one participant.

    Versioned and append-only at the storage layer (see
    app/database/repository.py) -- section 30 forbids silently overwriting
    older PersonModels.
    """

    participant_id: str
    version: int = 0
    hypotheses: dict[str, LatentHypothesis] = Field(default_factory=dict)
    life_context: str = ""
    major_events: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_now)

    def with_hypothesis(self, hyp: LatentHypothesis) -> "PersonModel":
        updated = self.model_copy(deep=True)
        updated.hypotheses[hyp.key] = hyp
        updated.version += 1
        updated.created_at = _now()
        return updated

    def active_hypotheses(self) -> dict[str, LatentHypothesis]:
        return {
            k: h
            for k, h in self.hypotheses.items()
            if h.status in (HypothesisStatus.ACTIVE, HypothesisStatus.EDITED)
        }
