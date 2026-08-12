from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from pydantic import BaseModel, Field

from app.models.enums import ResponderType, StrategyType


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class EmotionRating(BaseModel):
    type: str
    intensity: float = Field(ge=0.0, le=1.0)


class PredictedContent(BaseModel):
    """The content an LLM (Twin, baseline, or ground-truth simulator) produces.

    Deliberately excludes bookkeeping fields (ids, participant, responder
    type, timestamp) -- those are the calling code's responsibility, never
    the model's. See app/person_model/predictor.py.
    """

    action_choice: str
    free_text_response: str = ""
    emotions: list[EmotionRating] = Field(default_factory=list)
    goals_activated: list[str] = Field(default_factory=list)
    values_activated: list[str] = Field(default_factory=list)
    perceived_tradeoffs: list[str] = Field(default_factory=list)
    reasoning_summary: str = ""
    communication_strategy: StrategyType = StrategyType.OTHER
    likely_immediate_action: str = ""
    likely_followup_action: str = ""
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    uncertainty_notes: str = ""


class ResponseRecord(BaseModel):
    """Section 8 schema. Used identically for human and Twin/baseline responses."""

    id: str = Field(default_factory=lambda: uuid4().hex[:12])
    scenario_id: str
    participant_id: str
    responder_type: ResponderType

    action_choice: str
    free_text_response: str = ""

    emotions: list[EmotionRating] = Field(default_factory=list)
    goals_activated: list[str] = Field(default_factory=list)
    values_activated: list[str] = Field(default_factory=list)
    perceived_tradeoffs: list[str] = Field(default_factory=list)

    reasoning_summary: str = ""
    communication_strategy: StrategyType = StrategyType.OTHER

    likely_immediate_action: str = ""
    likely_followup_action: str = ""

    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    uncertainty_notes: str = ""

    timestamp: datetime = Field(default_factory=_now)

    @classmethod
    def from_predicted(
        cls,
        predicted: PredictedContent,
        *,
        scenario_id: str,
        participant_id: str,
        responder_type: ResponderType,
    ) -> "ResponseRecord":
        return cls(
            scenario_id=scenario_id,
            participant_id=participant_id,
            responder_type=responder_type,
            **predicted.model_dump(),
        )
