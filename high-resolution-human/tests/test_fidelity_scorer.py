from __future__ import annotations

from app.calibration.scorer import FidelityScorer
from app.models.enums import ResponderType, StrategyType
from app.models.response import EmotionRating, ResponseRecord


def _response(**overrides) -> ResponseRecord:
    defaults = dict(
        scenario_id="s1",
        participant_id="p1",
        responder_type=ResponderType.HUMAN,
        action_choice="stays and negotiates",
        emotions=[EmotionRating(type="frustration", intensity=0.7)],
        values_activated=["fairness_sensitivity"],
        reasoning_summary="Wants to protect the team's fairness. Underlying tendencies: fairness_sensitivity=high.",
        communication_strategy=StrategyType.NEGOTIATION,
        likely_followup_action="follows up in writing",
    )
    defaults.update(overrides)
    return ResponseRecord(**defaults)


def test_identical_responses_have_zero_loss(llm):
    scorer = FidelityScorer(llm)
    human = _response()
    twin = _response(responder_type=ResponderType.TWIN)
    result = scorer.score(human, twin)
    assert result.total_loss == 0.0
    assert result.total_fidelity == 1.0


def test_divergent_responses_have_positive_loss(llm):
    scorer = FidelityScorer(llm)
    human = _response()
    twin = _response(
        responder_type=ResponderType.TWIN,
        action_choice="walks away silently",
        emotions=[EmotionRating(type="calm", intensity=0.1)],
        values_activated=["autonomy_preference"],
        reasoning_summary="Prefers to avoid conflict. Underlying tendencies: autonomy_preference=high.",
        communication_strategy=StrategyType.WITHDRAWAL,
        likely_followup_action="says nothing further",
    )
    result = scorer.score(human, twin)
    assert result.total_loss > 0.0
    assert result.action_loss == 1.0
    assert result.strategy_loss == 1.0
    assert result.value_loss == 1.0
    assert 0.0 <= result.total_fidelity <= 1.0


def test_all_components_bounded(llm):
    scorer = FidelityScorer(llm)
    human = _response()
    twin = _response(responder_type=ResponderType.TWIN, emotions=[])
    result = scorer.score(human, twin)
    for value in result.components().values():
        assert 0.0 <= value <= 1.0
