from __future__ import annotations

from datetime import datetime

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Boolean
from sqlalchemy.orm import Mapped, mapped_column

from app.database.db import Base


class ParticipantORM(Base):
    __tablename__ = "participants"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    label: Mapped[str] = mapped_column(String)
    is_self_reported: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime)
    life_context: Mapped[str] = mapped_column(String, default="")
    notes: Mapped[str] = mapped_column(String, default="")


class PersonModelVersionORM(Base):
    __tablename__ = "person_model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    participant_id: Mapped[str] = mapped_column(ForeignKey("participants.id"), index=True)
    version: Mapped[int] = mapped_column(Integer)
    hypotheses_json: Mapped[dict] = mapped_column(JSON)
    life_context: Mapped[str] = mapped_column(String, default="")
    major_events_json: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime)


class EvidenceORM(Base):
    __tablename__ = "evidence"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    participant_id: Mapped[str] = mapped_column(ForeignKey("participants.id"), index=True)
    scenario_id: Mapped[str | None] = mapped_column(String, nullable=True)
    source: Mapped[str] = mapped_column(String)
    content: Mapped[str] = mapped_column(String)
    interpretation: Mapped[str] = mapped_column(String, default="")
    related_hypotheses_json: Mapped[list] = mapped_column(JSON, default=list)
    confidence_delta: Mapped[float] = mapped_column(Float, default=0.0)
    provenance: Mapped[str] = mapped_column(String, default="")
    timestamp: Mapped[datetime] = mapped_column(DateTime)


class CorrectionORM(Base):
    __tablename__ = "corrections"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    participant_id: Mapped[str] = mapped_column(ForeignKey("participants.id"), index=True)
    hypothesis_key: Mapped[str] = mapped_column(String)
    original_interpretation: Mapped[str] = mapped_column(String)
    participant_correction: Mapped[str] = mapped_column(String)
    timestamp: Mapped[datetime] = mapped_column(DateTime)


class ScenarioORM(Base):
    __tablename__ = "scenarios"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    prompt: Mapped[str] = mapped_column(String)
    domain: Mapped[str] = mapped_column(String)
    split: Mapped[str] = mapped_column(String)
    is_interview_question: Mapped[bool] = mapped_column(Boolean, default=False)
    value_tradeoffs_json: Mapped[list] = mapped_column(JSON, default=list)
    targets_hypotheses_json: Mapped[list] = mapped_column(JSON, default=list)
    ask_why: Mapped[bool] = mapped_column(Boolean, default=True)


class ResponseORM(Base):
    __tablename__ = "responses"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    scenario_id: Mapped[str] = mapped_column(String, index=True)
    participant_id: Mapped[str] = mapped_column(ForeignKey("participants.id"), index=True)
    responder_type: Mapped[str] = mapped_column(String)
    action_choice: Mapped[str] = mapped_column(String)
    free_text_response: Mapped[str] = mapped_column(String, default="")
    emotions_json: Mapped[list] = mapped_column(JSON, default=list)
    goals_json: Mapped[list] = mapped_column(JSON, default=list)
    values_json: Mapped[list] = mapped_column(JSON, default=list)
    tradeoffs_json: Mapped[list] = mapped_column(JSON, default=list)
    reasoning_summary: Mapped[str] = mapped_column(String, default="")
    communication_strategy: Mapped[str] = mapped_column(String, default="other")
    likely_immediate_action: Mapped[str] = mapped_column(String, default="")
    likely_followup_action: Mapped[str] = mapped_column(String, default="")
    confidence: Mapped[float] = mapped_column(Float, default=0.5)
    uncertainty_notes: Mapped[str] = mapped_column(String, default="")
    timestamp: Mapped[datetime] = mapped_column(DateTime)


class FidelityResultORM(Base):
    __tablename__ = "fidelity_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    participant_id: Mapped[str] = mapped_column(ForeignKey("participants.id"), index=True)
    scenario_id: Mapped[str] = mapped_column(String)
    twin_response_id: Mapped[str] = mapped_column(String)
    human_response_id: Mapped[str] = mapped_column(String)
    action_loss: Mapped[float] = mapped_column(Float)
    emotion_loss: Mapped[float] = mapped_column(Float)
    value_loss: Mapped[float] = mapped_column(Float)
    reasoning_loss: Mapped[float] = mapped_column(Float)
    strategy_loss: Mapped[float] = mapped_column(Float)
    temporal_loss: Mapped[float] = mapped_column(Float)
    weights_json: Mapped[dict] = mapped_column(JSON)
    total_loss: Mapped[float] = mapped_column(Float)
    total_fidelity: Mapped[float] = mapped_column(Float)
    calibration_observation_count: Mapped[int] = mapped_column(Integer)
    split: Mapped[str] = mapped_column(String, default="calibration")
    timestamp: Mapped[datetime] = mapped_column(DateTime)


class DecisionORM(Base):
    __tablename__ = "decisions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    participant_id: Mapped[str] = mapped_column(ForeignKey("participants.id"), index=True)
    hypothesis_key: Mapped[str] = mapped_column(String)
    decision: Mapped[str] = mapped_column(String)
    edited_value: Mapped[str | None] = mapped_column(String, nullable=True)
    rationale: Mapped[str] = mapped_column(String, default="")
    timestamp: Mapped[datetime] = mapped_column(DateTime)
