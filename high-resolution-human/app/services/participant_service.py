"""The facade every UI and test/demo entrypoint calls through.

Owns session lifecycle (one short-lived SQLAlchemy Session per call, safe
across Streamlit's rerun-the-whole-script execution model) and enforces the
architectural rules the rest of the codebase only documents:

- calibration-split rounds feed evidence + hypothesis updates back into the
  PersonModel; validation / hidden_test / out_of_domain_test rounds are
  scored and stored but NEVER turned into evidence or update proposals
  (section 12: "never calibrate using every collected scenario").
- the Twin's prediction is persisted (frozen) the moment it's produced, in
  ``start_round``, before any human answer exists.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.orm import Session, sessionmaker

from app.calibration.engine import CalibrationComparison, CalibrationEngine, CalibrationRound
from app.calibration.scorer import FidelityResult, FidelityScorer
from app.database import repository as repo
from app.database.db import init_db, make_engine, make_session_factory
from app.llm.base import LLMProvider
from app.models.enums import (
    EvidenceSource,
    HypothesisStatus,
    ReviewDecision,
    ResponderType,
    SplitType,
)
from app.models.evidence import Evidence
from app.models.person import Participant, PersonModel
from app.models.response import PredictedContent, ResponseRecord
from app.models.scenario import Scenario
from app.person_model.builder import build_initial_person_model
from app.person_model.schemas import UpdateProposal
from app.person_model.updater import apply_proposal
from app.person_model.uncertainty import confidence_label, confidence_level
from app.scenarios import generator, library


@dataclass
class CalibrationRoundResult:
    comparison: CalibrationComparison
    evidence_id: str


def seed_scenarios(session_factory: sessionmaker) -> None:
    with session_factory() as session:
        for scenario in library.get_all_scenarios():
            repo.upsert_scenario(session, scenario)


class ParticipantService:
    def __init__(self, llm: LLMProvider, db_path: str | None = None):
        self.llm = llm
        self.engine = CalibrationEngine(llm)
        self.scorer = FidelityScorer(llm)
        self._sql_engine = make_engine(db_path)
        init_db(self._sql_engine)
        self._session_factory = make_session_factory(self._sql_engine)
        seed_scenarios(self._session_factory)

    def _session(self) -> Session:
        return self._session_factory()

    # -- participants ---------------------------------------------------

    def create_participant(self, label: str, life_context: str = "") -> Participant:
        participant = Participant(label=label, life_context=life_context)
        with self._session() as session:
            repo.create_participant(session, participant)
        return participant

    def get_participant(self, participant_id: str) -> Participant | None:
        with self._session() as session:
            return repo.get_participant(session, participant_id)

    def list_participants(self) -> list[Participant]:
        with self._session() as session:
            return repo.list_participants(session)

    # -- interview (section 38 step 2) -----------------------------------

    def get_interview_questions(self) -> list[Scenario]:
        return library.get_interview_questions()

    def answered_scenario_ids(self, participant_id: str) -> set[str]:
        with self._session() as session:
            return {
                r.scenario_id
                for r in repo.list_responses(session, participant_id, responder_type=ResponderType.HUMAN)
            }

    def record_interview_answer(
        self, participant_id: str, scenario: Scenario, predicted: PredictedContent
    ) -> ResponseRecord:
        response = ResponseRecord.from_predicted(
            predicted,
            scenario_id=scenario.id,
            participant_id=participant_id,
            responder_type=ResponderType.HUMAN,
        )
        with self._session() as session:
            repo.save_response(session, response)
        return response

    def finalize_interview(self, participant_id: str) -> PersonModel:
        """Section 38 step 3: synthesize the initial PersonModel from interview answers."""
        interview_ids = {s.id for s in library.get_interview_questions()}
        with self._session() as session:
            responses = [
                r
                for r in repo.list_responses(session, participant_id, responder_type=ResponderType.HUMAN)
                if r.scenario_id in interview_ids
            ]
            model, evidence = build_initial_person_model(self.llm, participant_id, responses)
            for e in evidence:
                repo.add_evidence(session, e)
            repo.save_person_model_version(session, model)
        return model

    # -- person map (section 38 step 3) -----------------------------------

    def get_person_model(self, participant_id: str) -> PersonModel | None:
        with self._session() as session:
            return repo.get_latest_person_model(session, participant_id)

    def get_person_map(self, participant_id: str) -> list[dict]:
        model = self.get_person_model(participant_id)
        if model is None:
            return []
        return [
            {
                "key": h.key,
                "value": h.value,
                "confidence": h.confidence,
                "confidence_level": confidence_level(h).value,
                "confidence_label": confidence_label(h),
                "status": h.status.value,
                "contexts_observed": [d.value for d in h.contexts_observed],
                "contexts_untested": [d.value for d in h.contexts_untested],
                "n_supporting": len(h.supporting_evidence),
                "n_contradicting": len(h.contradicting_evidence),
                "provenance": h.provenance,
            }
            for h in sorted(model.hypotheses.values(), key=lambda h: h.key)
        ]

    # -- scenario selection (section 5 step 10 / Layer 7) ------------------

    def next_scenario(
        self, participant_id: str, split: SplitType = SplitType.CALIBRATION, active: bool = True
    ) -> Scenario | None:
        with self._session() as session:
            model = repo.get_latest_person_model(session, participant_id) or PersonModel(
                participant_id=participant_id, version=-1
            )
            candidates = repo.list_scenarios(session, split=split, is_interview_question=False)
            used_ids = {
                r.scenario_id
                for r in repo.list_responses(session, participant_id, responder_type=ResponderType.HUMAN)
            }
            if active:
                return generator.next_scenario_active(model, candidates, used_ids, split)
            round_index = len(used_ids)
            return generator.next_scenario_random(
                candidates, used_ids, split, participant_id, round_index
            )

    # -- calibration loop (section 5) --------------------------------------

    def start_round(self, participant_id: str, scenario: Scenario) -> CalibrationRound:
        """Freeze the Twin's prediction before any human answer exists."""
        with self._session() as session:
            model = repo.get_latest_person_model(session, participant_id) or PersonModel(
                participant_id=participant_id, version=-1
            )
            relevant_evidence = repo.list_relevant_evidence(session, participant_id, scenario)
            round_ = self.engine.start_round(model, scenario, relevant_evidence)
            repo.save_response(session, round_.twin_response)  # frozen, persisted immediately
        return round_

    def record_calibration_response(
        self, participant_id: str, round_: CalibrationRound, predicted_human: PredictedContent
    ) -> CalibrationRoundResult:
        """Calibration-split only: scores AND proposes hypothesis updates."""
        human = ResponseRecord.from_predicted(
            predicted_human,
            scenario_id=round_.scenario.id,
            participant_id=participant_id,
            responder_type=ResponderType.HUMAN,
        )
        with self._session() as session:
            repo.save_response(session, human)
            evidence = Evidence(
                participant_id=participant_id,
                scenario_id=round_.scenario.id,
                source=EvidenceSource.CALIBRATION_RESPONSE,
                content=human.free_text_response or human.reasoning_summary,
                related_hypotheses=list(round_.scenario.targets_hypotheses),
                provenance=f"calibration_round:{round_.scenario.id}",
            )
            repo.add_evidence(session, evidence)

            model = repo.get_latest_person_model(session, participant_id) or PersonModel(
                participant_id=participant_id, version=-1
            )
            comparison = self.engine.compare(model, round_, human)

            observation_count = len(repo.list_evidence(session, participant_id))
            repo.save_fidelity_result(
                session,
                participant_id=participant_id,
                scenario_id=round_.scenario.id,
                twin_response_id=round_.twin_response.id,
                human_response_id=human.id,
                fidelity=comparison.fidelity,
                calibration_observation_count=observation_count,
                split=SplitType.CALIBRATION,
            )
        return CalibrationRoundResult(comparison=comparison, evidence_id=evidence.id)

    def record_held_out_response(
        self, participant_id: str, round_: CalibrationRound, predicted_human: PredictedContent
    ) -> FidelityResult:
        """Validation / hidden_test / out_of_domain_test: score only, never learn from it.

        This is what keeps held-out evaluation honest (section 12) -- no
        Evidence and no UpdateProposal are ever created here.
        """
        human = ResponseRecord.from_predicted(
            predicted_human,
            scenario_id=round_.scenario.id,
            participant_id=participant_id,
            responder_type=ResponderType.HUMAN,
        )
        fidelity = self.scorer.score(human, round_.twin_response)
        with self._session() as session:
            repo.save_response(session, human)
            observation_count = len(repo.list_evidence(session, participant_id))
            repo.save_fidelity_result(
                session,
                participant_id=participant_id,
                scenario_id=round_.scenario.id,
                twin_response_id=round_.twin_response.id,
                human_response_id=human.id,
                fidelity=fidelity,
                calibration_observation_count=observation_count,
                split=round_.scenario.split,
            )
        return fidelity

    def apply_decision(
        self,
        participant_id: str,
        scenario: Scenario,
        proposal: UpdateProposal,
        decision: ReviewDecision,
        evidence_id: str,
        edited_value: str | None = None,
    ) -> PersonModel | None:
        """Section 5 step 8 / section 38 step 5: accept / edit / reject a proposed update.

        Always logs a Decision audit record. Only ACCEPT and EDIT produce a
        new PersonModel version -- REJECT and CONTEXT_DEPENDENT leave the
        model untouched but are still recorded, so the audit trail shows
        what the participant considered and declined.
        """
        with self._session() as session:
            repo.save_decision(
                session,
                participant_id=participant_id,
                hypothesis_key=proposal.key,
                decision=decision.value,
                edited_value=edited_value,
                rationale=proposal.rationale,
            )
            if decision not in (ReviewDecision.ACCEPT, ReviewDecision.EDIT):
                return None

            model = repo.get_latest_person_model(session, participant_id) or PersonModel(
                participant_id=participant_id, version=-1
            )
            status = HypothesisStatus.EDITED if decision == ReviewDecision.EDIT else HypothesisStatus.ACTIVE
            new_model = apply_proposal(
                model,
                proposal,
                decision_value=edited_value if decision == ReviewDecision.EDIT else None,
                status=status,
                observed_domain=scenario.domain,
                evidence_ids=[evidence_id],
            )
            repo.save_person_model_version(session, new_model)
        return new_model

    # -- evaluation / research dashboard -----------------------------------

    def research_dashboard(self, participant_id: str) -> dict:
        from app.evaluation.reports import research_dashboard

        with self._session() as session:
            return research_dashboard(session, participant_id)

    def resolution_curve(self, participant_id: str):
        from app.evaluation.fidelity import resolution_curve

        with self._session() as session:
            return resolution_curve(session, participant_id)

    # -- privacy (section 34) -----------------------------------------------

    def export_data(self, participant_id: str) -> dict:
        with self._session() as session:
            return repo.export_participant_data(session, participant_id)

    def import_data(self, data: dict) -> None:
        with self._session() as session:
            repo.import_participant_data(session, data)

    def delete_all_data(self, participant_id: str) -> None:
        with self._session() as session:
            repo.delete_all_data(session, participant_id)
