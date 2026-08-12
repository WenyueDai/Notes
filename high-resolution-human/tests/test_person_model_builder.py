from __future__ import annotations

from app.constants import CORE_DIMENSIONS
from app.llm.mock_provider import MockLLMProvider
from app.models.response import ResponseRecord
from app.person_model.builder import build_initial_person_model
from app.scenarios.library import get_interview_questions


def _answer_all_interview_questions(llm: MockLLMProvider, participant_id: str) -> list[ResponseRecord]:
    responses = []
    for q in get_interview_questions():
        predicted = llm.ground_truth_response(participant_id, q)
        responses.append(
            ResponseRecord.from_predicted(
                predicted,
                scenario_id=q.id,
                participant_id=participant_id,
                responder_type="human",
            )
        )
    return responses


def test_builder_covers_all_core_dimensions(llm: MockLLMProvider):
    responses = _answer_all_interview_questions(llm, "participant-builder")
    model, evidence = build_initial_person_model(llm, "participant-builder", responses)

    assert set(model.hypotheses) == set(CORE_DIMENSIONS)
    assert len(evidence) == len(responses)
    # 20 questions / 6 dimensions ~= 3-4 each -> should clear the "untested" floor.
    for dim, hyp in model.hypotheses.items():
        assert hyp.confidence > 0.15, dim


def test_builder_hypotheses_match_hidden_ground_truth(llm: MockLLMProvider):
    participant_id = "participant-builder-2"
    responses = _answer_all_interview_questions(llm, participant_id)
    model, _ = build_initial_person_model(llm, participant_id, responses)

    for dim in CORE_DIMENSIONS:
        true_label = "high" if llm.hidden_value(participant_id, dim) >= 0.5 else "low"
        assert model.hypotheses[dim].value.startswith(true_label)


def test_builder_with_no_answers_marks_everything_untested(llm: MockLLMProvider):
    model, evidence = build_initial_person_model(llm, "participant-empty", [])
    assert evidence == []
    for hyp in model.hypotheses.values():
        assert hyp.confidence == 0.15
        assert not hyp.value.startswith(("high", "low"))
