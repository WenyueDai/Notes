from __future__ import annotations

import pytest

from app.llm.base import GenerationConfig
from app.llm.mock_provider import MockLLMProvider
from app.models.enums import Domain, SplitType
from app.models.person import LatentHypothesis
from app.models.response import PredictedContent
from app.models.scenario import Scenario
from app.person_model.schemas import InitialPersonModelDraft, UpdateProposalDraft


@pytest.fixture
def scenario() -> Scenario:
    return Scenario(
        id="s1",
        prompt="Take the job or stay?",
        domain=Domain.WORK,
        split=SplitType.CALIBRATION,
        targets_hypotheses=["autonomy_preference"],
    )


def test_generate_is_deterministic(llm: MockLLMProvider):
    a = llm.generate("hello", GenerationConfig(seed=1))
    b = llm.generate("hello", GenerationConfig(seed=1))
    c = llm.generate("hello", GenerationConfig(seed=2))
    assert a == b
    assert a != c


def test_embed_is_deterministic_and_normalized(llm: MockLLMProvider):
    v1 = llm.embed("autonomy_preference=high")
    v2 = llm.embed("autonomy_preference=high")
    assert v1 == v2
    norm = sum(x * x for x in v1) ** 0.5
    assert abs(norm - 1.0) < 1e-9 or norm == 0.0


def test_embed_similar_text_more_similar_than_dissimilar(llm: MockLLMProvider):
    from app.utils.vectors import cosine_similarity

    a = llm.embed("autonomy_preference=high fairness_sensitivity=low")
    b = llm.embed("autonomy_preference=high fairness_sensitivity=low extra words here")
    c = llm.embed("completely unrelated text about something else entirely")

    assert cosine_similarity(a, b) > cosine_similarity(a, c)


def test_ground_truth_response_is_deterministic(llm: MockLLMProvider, scenario: Scenario):
    r1 = llm.ground_truth_response("participant-1", scenario)
    r2 = llm.ground_truth_response("participant-1", scenario)
    assert r1 == r2


def test_ground_truth_response_varies_by_participant(llm: MockLLMProvider, scenario: Scenario):
    outcomes = {
        llm.ground_truth_response(f"participant-{i}", scenario).action_choice for i in range(10)
    }
    assert len(outcomes) > 1  # not the same canned answer for every participant


def test_structured_generate_rejects_unknown_schema(llm: MockLLMProvider):
    with pytest.raises(ValueError):
        llm.structured_generate("prompt", LatentHypothesis)


def test_fill_predicted_content_uses_known_traits(llm: MockLLMProvider):
    prompt = (
        "SCENARIO:\nsomething\n\n"
        "TARGET DIMENSIONS: autonomy_preference\n\n"
        "KNOWN TRAITS:\n- autonomy_preference: high (confidence 0.80)\n\n"
        "RELEVANT EVIDENCE:\n(none)\n"
    )
    result: PredictedContent = llm.structured_generate(prompt, PredictedContent)
    assert "high" in result.action_choice.lower()
    assert result.uncertainty_notes == ""
    assert result.confidence == pytest.approx(0.80)


def test_fill_predicted_content_defaults_when_unknown(llm: MockLLMProvider):
    prompt = "SCENARIO:\nsomething\n\nTARGET DIMENSIONS: risk_tolerance\n\nKNOWN TRAITS:\n(no calibrated traits yet)\n"
    result: PredictedContent = llm.structured_generate(prompt, PredictedContent)
    assert result.uncertainty_notes != ""
    assert result.confidence < 0.5


def test_person_model_draft_flags_untested_dimensions(llm: MockLLMProvider):
    prompt = (
        "DIMENSIONS TO ASSESS: autonomy_preference, fairness_sensitivity\n\n"
        "INTERVIEW TRANSCRIPT:\nQ: x\nA: I did the thing. Underlying tendencies: autonomy_preference=high.\n"
    )
    draft: InitialPersonModelDraft = llm.structured_generate(prompt, InitialPersonModelDraft)
    by_key = {d.key: d for d in draft.hypotheses}
    assert by_key["autonomy_preference"].value.startswith("high")
    assert by_key["autonomy_preference"].confidence > 0.15
    assert not by_key["fairness_sensitivity"].value.startswith(("high", "low"))
    assert by_key["fairness_sensitivity"].confidence == pytest.approx(0.15)


def test_update_proposal_detects_contradiction(llm: MockLLMProvider):
    prompt = (
        "EXISTING HYPOTHESES:\n- autonomy_preference: high (confidence 0.60)\n\n"
        "HUMAN RESPONSE:\nI deferred to the group. Underlying tendencies: autonomy_preference=low.\n\n"
        "TWIN PREDICTION:\nI acted independently. Underlying tendencies: autonomy_preference=high.\n"
    )
    draft: UpdateProposalDraft = llm.structured_generate(prompt, UpdateProposalDraft)
    assert len(draft.proposals) == 1
    proposal = draft.proposals[0]
    assert proposal.is_contradiction
    assert proposal.proposed_confidence < 0.60
