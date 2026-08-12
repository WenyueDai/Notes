"""Translates between Pydantic domain models (app.models) and ORM rows.

Nothing outside this module and app/database/orm.py should import SQLAlchemy
-- the rest of the codebase works only with the Pydantic models, so storage
can change without touching application logic.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.calibration.scorer import FidelityResult
from app.database.orm import (
    CorrectionORM,
    DecisionORM,
    EvidenceORM,
    FidelityResultORM,
    ParticipantORM,
    PersonModelVersionORM,
    ResponseORM,
    ScenarioORM,
)
from app.models.enums import Domain, ResponderType, SplitType
from app.models.evidence import Correction, Evidence
from app.models.person import LatentHypothesis, PersonModel, Participant
from app.models.response import EmotionRating, ResponseRecord
from app.models.scenario import Scenario


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


# -- participants ------------------------------------------------------------


def create_participant(session: Session, participant: Participant) -> None:
    session.add(
        ParticipantORM(
            id=participant.id,
            label=participant.label,
            is_self_reported=participant.is_self_reported,
            created_at=participant.created_at,
            life_context=participant.life_context,
            notes=participant.notes,
        )
    )
    session.commit()


def get_participant(session: Session, participant_id: str) -> Participant | None:
    row = session.get(ParticipantORM, participant_id)
    if row is None:
        return None
    return Participant(
        id=row.id,
        label=row.label,
        is_self_reported=row.is_self_reported,
        created_at=row.created_at,
        life_context=row.life_context,
        notes=row.notes,
    )


def list_participants(session: Session) -> list[Participant]:
    rows = session.scalars(select(ParticipantORM).order_by(ParticipantORM.created_at)).all()
    return [
        Participant(
            id=r.id,
            label=r.label,
            is_self_reported=r.is_self_reported,
            created_at=r.created_at,
            life_context=r.life_context,
            notes=r.notes,
        )
        for r in rows
    ]


# -- person model versions (append-only; section 30) -------------------------


def save_person_model_version(session: Session, model: PersonModel) -> None:
    session.add(
        PersonModelVersionORM(
            participant_id=model.participant_id,
            version=model.version,
            hypotheses_json={k: h.model_dump(mode="json") for k, h in model.hypotheses.items()},
            life_context=model.life_context,
            major_events_json=list(model.major_events),
            created_at=model.created_at,
        )
    )
    session.commit()


def _person_model_from_row(row: PersonModelVersionORM) -> PersonModel:
    return PersonModel(
        participant_id=row.participant_id,
        version=row.version,
        hypotheses={
            k: LatentHypothesis.model_validate(v) for k, v in row.hypotheses_json.items()
        },
        life_context=row.life_context,
        major_events=list(row.major_events_json),
        created_at=row.created_at,
    )


def get_latest_person_model(session: Session, participant_id: str) -> PersonModel | None:
    row = session.scalars(
        select(PersonModelVersionORM)
        .where(PersonModelVersionORM.participant_id == participant_id)
        .order_by(PersonModelVersionORM.version.desc())
        .limit(1)
    ).first()
    return _person_model_from_row(row) if row else None


def list_person_model_versions(session: Session, participant_id: str) -> list[PersonModel]:
    rows = session.scalars(
        select(PersonModelVersionORM)
        .where(PersonModelVersionORM.participant_id == participant_id)
        .order_by(PersonModelVersionORM.version)
    ).all()
    return [_person_model_from_row(r) for r in rows]


# -- evidence & corrections ---------------------------------------------------


def add_evidence(session: Session, evidence: Evidence) -> None:
    session.add(
        EvidenceORM(
            id=evidence.id,
            participant_id=evidence.participant_id,
            scenario_id=evidence.scenario_id,
            source=evidence.source.value,
            content=evidence.content,
            interpretation=evidence.interpretation,
            related_hypotheses_json=list(evidence.related_hypotheses),
            confidence_delta=evidence.confidence_delta,
            provenance=evidence.provenance,
            timestamp=evidence.timestamp,
        )
    )
    session.commit()


def _evidence_from_row(row: EvidenceORM) -> Evidence:
    return Evidence(
        id=row.id,
        participant_id=row.participant_id,
        scenario_id=row.scenario_id,
        source=row.source,
        content=row.content,
        interpretation=row.interpretation,
        related_hypotheses=list(row.related_hypotheses_json),
        confidence_delta=row.confidence_delta,
        provenance=row.provenance,
        timestamp=row.timestamp,
    )


def list_evidence(session: Session, participant_id: str) -> list[Evidence]:
    rows = session.scalars(
        select(EvidenceORM)
        .where(EvidenceORM.participant_id == participant_id)
        .order_by(EvidenceORM.timestamp)
    ).all()
    return [_evidence_from_row(r) for r in rows]


def list_relevant_evidence(
    session: Session, participant_id: str, scenario: Scenario, limit: int = 10
) -> list[Evidence]:
    """Layer 4 retrieval: only evidence plausibly relevant to this scenario.

    Milestone 1 uses a simple relevance filter (evidence tied to a hypothesis
    this scenario targets, or evidence from the same domain), not a vector
    index -- adequate at this data scale and easy to audit.
    """
    all_evidence = list_evidence(session, participant_id)
    if not scenario.targets_hypotheses:
        return all_evidence[-limit:]
    relevant = [
        e
        for e in all_evidence
        if set(e.related_hypotheses) & set(scenario.targets_hypotheses)
    ]
    if len(relevant) < limit:
        relevant = relevant + [e for e in all_evidence if e not in relevant]
    return relevant[-limit:]


def add_correction(session: Session, correction: Correction) -> None:
    session.add(
        CorrectionORM(
            id=correction.id,
            participant_id=correction.participant_id,
            hypothesis_key=correction.hypothesis_key,
            original_interpretation=correction.original_interpretation,
            participant_correction=correction.participant_correction,
            timestamp=correction.timestamp,
        )
    )
    session.commit()


def list_corrections(session: Session, participant_id: str) -> list[Correction]:
    rows = session.scalars(
        select(CorrectionORM).where(CorrectionORM.participant_id == participant_id)
    ).all()
    return [
        Correction(
            id=r.id,
            participant_id=r.participant_id,
            hypothesis_key=r.hypothesis_key,
            original_interpretation=r.original_interpretation,
            participant_correction=r.participant_correction,
            timestamp=r.timestamp,
        )
        for r in rows
    ]


# -- scenarios -----------------------------------------------------------------


def upsert_scenario(session: Session, scenario: Scenario) -> None:
    """Idempotent seed: re-running the static library seed is always safe."""
    row = session.get(ScenarioORM, scenario.id)
    if row is None:
        row = ScenarioORM(id=scenario.id)
        session.add(row)
    row.prompt = scenario.prompt
    row.domain = scenario.domain.value
    row.split = scenario.split.value
    row.is_interview_question = scenario.is_interview_question
    row.value_tradeoffs_json = list(scenario.value_tradeoffs)
    row.targets_hypotheses_json = list(scenario.targets_hypotheses)
    row.ask_why = scenario.ask_why
    session.commit()


def _scenario_from_row(row: ScenarioORM) -> Scenario:
    return Scenario(
        id=row.id,
        prompt=row.prompt,
        domain=Domain(row.domain),
        split=SplitType(row.split),
        is_interview_question=row.is_interview_question,
        value_tradeoffs=list(row.value_tradeoffs_json),
        targets_hypotheses=list(row.targets_hypotheses_json),
        ask_why=row.ask_why,
    )


def get_scenario(session: Session, scenario_id: str) -> Scenario | None:
    row = session.get(ScenarioORM, scenario_id)
    return _scenario_from_row(row) if row else None


def list_scenarios(
    session: Session,
    *,
    split: SplitType | None = None,
    is_interview_question: bool | None = None,
) -> list[Scenario]:
    stmt = select(ScenarioORM)
    if split is not None:
        stmt = stmt.where(ScenarioORM.split == split.value)
    if is_interview_question is not None:
        stmt = stmt.where(ScenarioORM.is_interview_question == is_interview_question)
    rows = session.scalars(stmt.order_by(ScenarioORM.id)).all()
    return [_scenario_from_row(r) for r in rows]


# -- responses -------------------------------------------------------------


def save_response(session: Session, response: ResponseRecord) -> None:
    session.add(
        ResponseORM(
            id=response.id,
            scenario_id=response.scenario_id,
            participant_id=response.participant_id,
            responder_type=response.responder_type.value,
            action_choice=response.action_choice,
            free_text_response=response.free_text_response,
            emotions_json=[e.model_dump(mode="json") for e in response.emotions],
            goals_json=list(response.goals_activated),
            values_json=list(response.values_activated),
            tradeoffs_json=list(response.perceived_tradeoffs),
            reasoning_summary=response.reasoning_summary,
            communication_strategy=response.communication_strategy.value,
            likely_immediate_action=response.likely_immediate_action,
            likely_followup_action=response.likely_followup_action,
            confidence=response.confidence,
            uncertainty_notes=response.uncertainty_notes,
            timestamp=response.timestamp,
        )
    )
    session.commit()


def _response_from_row(row: ResponseORM) -> ResponseRecord:
    return ResponseRecord(
        id=row.id,
        scenario_id=row.scenario_id,
        participant_id=row.participant_id,
        responder_type=ResponderType(row.responder_type),
        action_choice=row.action_choice,
        free_text_response=row.free_text_response,
        emotions=[EmotionRating.model_validate(e) for e in row.emotions_json],
        goals_activated=list(row.goals_json),
        values_activated=list(row.values_json),
        perceived_tradeoffs=list(row.tradeoffs_json),
        reasoning_summary=row.reasoning_summary,
        communication_strategy=row.communication_strategy,
        likely_immediate_action=row.likely_immediate_action,
        likely_followup_action=row.likely_followup_action,
        confidence=row.confidence,
        uncertainty_notes=row.uncertainty_notes,
        timestamp=row.timestamp,
    )


def list_responses(
    session: Session,
    participant_id: str,
    *,
    scenario_id: str | None = None,
    responder_type: ResponderType | None = None,
) -> list[ResponseRecord]:
    stmt = select(ResponseORM).where(ResponseORM.participant_id == participant_id)
    if scenario_id is not None:
        stmt = stmt.where(ResponseORM.scenario_id == scenario_id)
    if responder_type is not None:
        stmt = stmt.where(ResponseORM.responder_type == responder_type.value)
    rows = session.scalars(stmt.order_by(ResponseORM.timestamp)).all()
    return [_response_from_row(r) for r in rows]


# -- fidelity results (Layer 6 output; resolution curve input) --------------


def save_fidelity_result(
    session: Session,
    *,
    participant_id: str,
    scenario_id: str,
    twin_response_id: str,
    human_response_id: str,
    fidelity: FidelityResult,
    calibration_observation_count: int,
    split: SplitType,
) -> None:
    session.add(
        FidelityResultORM(
            participant_id=participant_id,
            scenario_id=scenario_id,
            twin_response_id=twin_response_id,
            human_response_id=human_response_id,
            action_loss=fidelity.action_loss,
            emotion_loss=fidelity.emotion_loss,
            value_loss=fidelity.value_loss,
            reasoning_loss=fidelity.reasoning_loss,
            strategy_loss=fidelity.strategy_loss,
            temporal_loss=fidelity.temporal_loss,
            weights_json=dict(fidelity.weights),
            total_loss=fidelity.total_loss,
            total_fidelity=fidelity.total_fidelity,
            calibration_observation_count=calibration_observation_count,
            split=split.value,
            timestamp=_now(),
        )
    )
    session.commit()


def list_fidelity_results(session: Session, participant_id: str) -> list[dict]:
    rows = session.scalars(
        select(FidelityResultORM)
        .where(FidelityResultORM.participant_id == participant_id)
        .order_by(FidelityResultORM.timestamp)
    ).all()
    return [
        {
            "scenario_id": r.scenario_id,
            "action_loss": r.action_loss,
            "emotion_loss": r.emotion_loss,
            "value_loss": r.value_loss,
            "reasoning_loss": r.reasoning_loss,
            "strategy_loss": r.strategy_loss,
            "temporal_loss": r.temporal_loss,
            "total_loss": r.total_loss,
            "total_fidelity": r.total_fidelity,
            "calibration_observation_count": r.calibration_observation_count,
            "split": r.split,
            "timestamp": r.timestamp,
        }
        for r in rows
    ]


# -- decisions (accept/edit/reject audit trail; section 33/38) --------------


def save_decision(
    session: Session,
    *,
    participant_id: str,
    hypothesis_key: str,
    decision: str,
    edited_value: str | None,
    rationale: str,
) -> None:
    session.add(
        DecisionORM(
            participant_id=participant_id,
            hypothesis_key=hypothesis_key,
            decision=decision,
            edited_value=edited_value,
            rationale=rationale,
            timestamp=_now(),
        )
    )
    session.commit()


# -- privacy: delete-all / export / import (section 34) ----------------------


def delete_all_data(session: Session, participant_id: str) -> None:
    for model in (
        PersonModelVersionORM,
        EvidenceORM,
        CorrectionORM,
        ResponseORM,
        FidelityResultORM,
        DecisionORM,
    ):
        session.execute(delete(model).where(model.participant_id == participant_id))
    session.execute(delete(ParticipantORM).where(ParticipantORM.id == participant_id))
    session.commit()


def export_participant_data(session: Session, participant_id: str) -> dict:
    participant = get_participant(session, participant_id)
    if participant is None:
        raise ValueError(f"No participant with id {participant_id!r}")
    return {
        "participant": participant.model_dump(mode="json"),
        "person_model_versions": [
            m.model_dump(mode="json") for m in list_person_model_versions(session, participant_id)
        ],
        "evidence": [e.model_dump(mode="json") for e in list_evidence(session, participant_id)],
        "corrections": [c.model_dump(mode="json") for c in list_corrections(session, participant_id)],
        "responses": [r.model_dump(mode="json") for r in list_responses(session, participant_id)],
        "fidelity_results": list_fidelity_results(session, participant_id),
    }


def import_participant_data(session: Session, data: dict) -> None:
    participant = Participant.model_validate(data["participant"])
    if get_participant(session, participant.id) is None:
        create_participant(session, participant)
    for m in data.get("person_model_versions", []):
        save_person_model_version(session, PersonModel.model_validate(m))
    for e in data.get("evidence", []):
        add_evidence(session, Evidence.model_validate(e))
    for c in data.get("corrections", []):
        add_correction(session, Correction.model_validate(c))
    for r in data.get("responses", []):
        save_response(session, ResponseRecord.model_validate(r))
