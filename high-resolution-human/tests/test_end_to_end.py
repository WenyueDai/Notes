"""Integration test for the whole Milestone 1 vertical slice (spec section 48):
create participant -> interview -> PersonModel -> calibration loop with
accept/edit/reject -> held-out evaluation -> resolution curve.

Uses MockLLMProvider.ground_truth_response as a stand-in for a real human,
exactly as scripts/run_demo.py does, so the whole loop is deterministic and
requires no API key.
"""

from __future__ import annotations

from app.models.enums import ReviewDecision, SplitType
from app.scenarios.library import get_interview_questions

UNTOUCHED_DIMENSIONS = {"uncertainty_tolerance", "novelty_preference", "risk_tolerance"}


def _run_interview_partially(service, participant_id: str) -> None:
    """Only answer interview questions for dimensions NOT in UNTOUCHED_DIMENSIONS,
    so those three stay genuinely untested after finalize_interview -- giving the
    calibration loop something unambiguous to improve.
    """
    for q in get_interview_questions():
        if q.targets_hypotheses and q.targets_hypotheses[0] in UNTOUCHED_DIMENSIONS:
            continue
        predicted = service.llm.ground_truth_response(participant_id, q)
        service.record_interview_answer(participant_id, q, predicted)


def test_full_milestone_1_loop(service):
    participant = service.create_participant("Test Participant")
    participant_id = participant.id

    _run_interview_partially(service, participant_id)
    model = service.finalize_interview(participant_id)

    for dim in UNTOUCHED_DIMENSIONS:
        assert model.hypotheses[dim].confidence == 0.15
    for dim in set(model.hypotheses) - UNTOUCHED_DIMENSIONS:
        assert model.hypotheses[dim].confidence > 0.15

    # -- baseline: held-out fidelity on risk_tolerance before any calibration --
    from app.database import repository as repo

    with service._session() as session:
        held_out_scenario = next(
            s
            for s in repo.list_scenarios(session, split=SplitType.HIDDEN_TEST)
            if s.targets_hypotheses == ["risk_tolerance"]
        )

    round_before = service.start_round(participant_id, held_out_scenario)
    human_before = service.llm.ground_truth_response(participant_id, held_out_scenario)
    fidelity_before = service.record_held_out_response(participant_id, round_before, human_before)

    # -- calibrate: active learning should target the untested dimensions first --
    for _ in range(6):
        scenario = service.next_scenario(participant_id, split=SplitType.CALIBRATION, active=True)
        if scenario is None:
            break
        round_ = service.start_round(participant_id, scenario)
        human_predicted = service.llm.ground_truth_response(participant_id, scenario)
        result = service.record_calibration_response(participant_id, round_, human_predicted)
        for proposal in result.comparison.proposals:
            service.apply_decision(
                participant_id, scenario, proposal, ReviewDecision.ACCEPT, result.evidence_id
            )

    updated_model = service.get_person_model(participant_id)
    assert updated_model.version > model.version
    assert updated_model.hypotheses["risk_tolerance"].confidence > 0.15

    # -- re-measure the exact same held-out scenario --
    round_after = service.start_round(participant_id, held_out_scenario)
    human_after = service.llm.ground_truth_response(participant_id, held_out_scenario)
    fidelity_after = service.record_held_out_response(participant_id, round_after, human_after)

    true_label = "high" if service.llm.hidden_value(participant_id, "risk_tolerance") >= 0.5 else "low"
    assert updated_model.hypotheses["risk_tolerance"].value.startswith(true_label)
    assert round_after.twin_response.action_choice == human_after.action_choice
    assert fidelity_after.total_fidelity >= fidelity_before.total_fidelity

    curve = service.resolution_curve(participant_id)
    assert not curve.empty
    assert set(curve["split"]) <= {"validation", "hidden_test", "out_of_domain_test"}


def test_reject_leaves_model_unchanged(service):
    participant = service.create_participant("Rejector")
    participant_id = participant.id
    _run_interview_partially(service, participant_id)
    model_before = service.finalize_interview(participant_id)

    scenario = service.next_scenario(participant_id, split=SplitType.CALIBRATION, active=True)
    round_ = service.start_round(participant_id, scenario)
    human_predicted = service.llm.ground_truth_response(participant_id, scenario)
    result = service.record_calibration_response(participant_id, round_, human_predicted)

    for proposal in result.comparison.proposals:
        service.apply_decision(
            participant_id, scenario, proposal, ReviewDecision.REJECT, result.evidence_id
        )

    model_after = service.get_person_model(participant_id)
    assert model_after.version == model_before.version


def test_export_and_delete_all_data(service):
    participant = service.create_participant("Exportee")
    participant_id = participant.id
    _run_interview_partially(service, participant_id)
    service.finalize_interview(participant_id)

    data = service.export_data(participant_id)
    assert data["participant"]["id"] == participant_id
    assert len(data["person_model_versions"]) == 1

    service.delete_all_data(participant_id)
    assert service.get_participant(participant_id) is None
