from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.models.enums import HypothesisStatus, ResponderType
from app.models.person import LatentHypothesis, PersonModel
from app.models.response import EmotionRating, PredictedContent, ResponseRecord


def test_latent_hypothesis_confidence_bounds():
    with pytest.raises(ValidationError):
        LatentHypothesis(key="x", value="high something", confidence=1.5)


def test_person_model_with_hypothesis_bumps_version_and_is_immutable():
    model = PersonModel(participant_id="p1", version=0)
    hyp = LatentHypothesis(key="autonomy_preference", value="high freedom", confidence=0.6)
    updated = model.with_hypothesis(hyp)

    assert model.version == 0
    assert "autonomy_preference" not in model.hypotheses
    assert updated.version == 1
    assert updated.hypotheses["autonomy_preference"].confidence == 0.6


def test_active_hypotheses_excludes_rejected():
    model = PersonModel(participant_id="p1")
    active = LatentHypothesis(key="a", value="high x", confidence=0.6, status=HypothesisStatus.ACTIVE)
    rejected = LatentHypothesis(key="b", value="low y", confidence=0.3, status=HypothesisStatus.REJECTED)
    model.hypotheses = {"a": active, "b": rejected}

    assert set(model.active_hypotheses()) == {"a"}


def test_response_record_from_predicted_copies_all_fields():
    predicted = PredictedContent(
        action_choice="does the thing",
        free_text_response="because reasons",
        emotions=[EmotionRating(type="calm", intensity=0.5)],
        values_activated=["autonomy_preference"],
    )
    record = ResponseRecord.from_predicted(
        predicted, scenario_id="s1", participant_id="p1", responder_type=ResponderType.TWIN
    )
    assert record.action_choice == "does the thing"
    assert record.scenario_id == "s1"
    assert record.responder_type == ResponderType.TWIN
    assert record.values_activated == ["autonomy_preference"]
