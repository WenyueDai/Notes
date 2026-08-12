from __future__ import annotations

from app.models.enums import Domain, HypothesisStatus, ResponderType, SplitType
from app.models.person import LatentHypothesis, PersonModel
from app.models.scenario import Scenario
from app.person_model.predictor import predict_twin_response


def _scenario() -> Scenario:
    return Scenario(
        id="s1",
        prompt="Do the thing or not?",
        domain=Domain.WORK,
        split=SplitType.CALIBRATION,
        targets_hypotheses=["autonomy_preference"],
    )


def test_predict_with_empty_model_is_uncertain(llm):
    model = PersonModel(participant_id="p1")
    response = predict_twin_response(llm, model, _scenario(), [])
    assert response.responder_type == ResponderType.TWIN
    assert response.uncertainty_notes != ""
    assert response.confidence < 0.5


def test_predict_uses_calibrated_hypothesis(llm):
    model = PersonModel(participant_id="p1")
    model.hypotheses["autonomy_preference"] = LatentHypothesis(
        key="autonomy_preference",
        value="high prioritizes independent action",
        confidence=0.9,
        status=HypothesisStatus.ACTIVE,
        contexts_observed=[Domain.WORK, Domain.MONEY, Domain.FRIENDSHIP],
    )
    response = predict_twin_response(llm, model, _scenario(), [])
    assert response.uncertainty_notes == ""
    assert "high" in response.action_choice.lower()
    assert response.confidence == 0.9
