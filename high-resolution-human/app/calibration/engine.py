from __future__ import annotations

from dataclasses import dataclass

from app.calibration.scorer import FidelityResult, FidelityScorer
from app.llm.base import LLMProvider
from app.models.evidence import Evidence
from app.models.person import PersonModel
from app.models.response import ResponseRecord
from app.models.scenario import Scenario
from app.person_model.predictor import predict_twin_response
from app.person_model.schemas import UpdateProposal
from app.person_model.updater import propose_updates


@dataclass
class CalibrationRound:
    scenario: Scenario
    twin_response: ResponseRecord


@dataclass
class CalibrationComparison:
    scenario: Scenario
    human_response: ResponseRecord
    twin_response: ResponseRecord
    fidelity: FidelityResult
    proposals: list[UpdateProposal]


class CalibrationEngine:
    """Layer 6: orchestrates one round of the calibration loop (spec section 5).

    Stateless with respect to storage -- callers (app/services) persist
    evidence and PersonModel versions. The loop's core invariant, "the Twin
    must always make its prediction before seeing the human answer," is
    enforced by this API's shape rather than by convention: ``start_round``
    never accepts a human response, and ``compare`` requires an already-frozen
    ``CalibrationRound`` produced by a prior ``start_round`` call.
    """

    def __init__(self, llm: LLMProvider, scorer: FidelityScorer | None = None):
        self.llm = llm
        self.scorer = scorer or FidelityScorer(llm)

    def start_round(
        self,
        person_model: PersonModel,
        scenario: Scenario,
        relevant_evidence: list[Evidence],
    ) -> CalibrationRound:
        """Freeze the Twin's prediction. Call this BEFORE the human answers."""
        twin_response = predict_twin_response(self.llm, person_model, scenario, relevant_evidence)
        return CalibrationRound(scenario=scenario, twin_response=twin_response)

    def compare(
        self,
        person_model: PersonModel,
        round_: CalibrationRound,
        human_response: ResponseRecord,
    ) -> CalibrationComparison:
        """Score the frozen Twin prediction against the real answer, propose updates."""
        fidelity = self.scorer.score(human_response, round_.twin_response)
        proposals = propose_updates(
            self.llm, person_model, round_.scenario, human_response, round_.twin_response
        )
        return CalibrationComparison(
            scenario=round_.scenario,
            human_response=human_response,
            twin_response=round_.twin_response,
            fidelity=fidelity,
            proposals=proposals,
        )
