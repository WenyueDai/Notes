from __future__ import annotations

from app.calibration.engine import CalibrationEngine
from app.models.enums import Domain, ResponderType, SplitType
from app.models.person import PersonModel
from app.models.response import ResponseRecord
from app.models.scenario import Scenario


def _scenario() -> Scenario:
    return Scenario(
        id="s1",
        prompt="Take the offer or not?",
        domain=Domain.WORK,
        split=SplitType.CALIBRATION,
        targets_hypotheses=["autonomy_preference"],
    )


def test_start_round_freezes_twin_before_human_is_known(llm):
    engine = CalibrationEngine(llm)
    model = PersonModel(participant_id="p1")
    round_ = engine.start_round(model, _scenario(), [])
    assert round_.twin_response.responder_type == ResponderType.TWIN
    assert round_.scenario.id == "s1"


def test_compare_scores_and_proposes_updates(llm):
    engine = CalibrationEngine(llm)
    model = PersonModel(participant_id="p1")
    scenario = _scenario()
    round_ = engine.start_round(model, scenario, [])

    human_predicted = llm.ground_truth_response("p1", scenario)
    human = ResponseRecord.from_predicted(
        human_predicted, scenario_id=scenario.id, participant_id="p1", responder_type=ResponderType.HUMAN
    )

    comparison = engine.compare(model, round_, human)
    assert comparison.fidelity.total_fidelity is not None
    assert any(p.key == "autonomy_preference" for p in comparison.proposals)


def test_repeated_round_after_accepting_matches_ground_truth(llm):
    """A minimal, direct proof of the calibration mechanic (RQ1 groundwork):
    once a dimension's true label is accepted into the PersonModel, the Twin's
    next prediction for a scenario targeting that dimension matches it exactly.
    """
    from app.models.enums import HypothesisStatus
    from app.person_model.updater import apply_proposal

    engine = CalibrationEngine(llm)
    participant_id = "p-repeat"
    model = PersonModel(participant_id=participant_id)
    scenario = _scenario()

    round_1 = engine.start_round(model, scenario, [])
    human_predicted = llm.ground_truth_response(participant_id, scenario)
    human = ResponseRecord.from_predicted(
        human_predicted, scenario_id=scenario.id, participant_id=participant_id, responder_type=ResponderType.HUMAN
    )
    comparison = engine.compare(model, round_1, human)
    proposal = next(p for p in comparison.proposals if p.key == "autonomy_preference")

    model = apply_proposal(
        model,
        proposal,
        decision_value=None,
        status=HypothesisStatus.ACTIVE,
        observed_domain=scenario.domain,
        evidence_ids=["ev1"],
    )

    round_2 = engine.start_round(model, scenario, [])
    assert round_2.twin_response.action_choice == human.action_choice
