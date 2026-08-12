from __future__ import annotations

from pydantic import BaseModel

from app.llm.base import LLMProvider
from app.models.response import ResponseRecord
from app.utils.vectors import cosine_similarity

DEFAULT_WEIGHTS: dict[str, float] = {
    "action": 0.25,
    "emotion": 0.15,
    "value": 0.20,
    "reasoning": 0.20,
    "strategy": 0.10,
    "temporal": 0.10,
}


class FidelityResult(BaseModel):
    """Section 10/11: L_total decomposed into its named components.

    Every component is a *loss* in [0, 1] (0 = perfect fidelity). Never
    collapse this into a single number for display without also showing the
    components -- that reproduces exactly the "87% compatible" failure mode
    the project's product philosophy forbids for DyadSim, and the same
    caution applies here to individual predictive fidelity.
    """

    action_loss: float
    emotion_loss: float
    value_loss: float
    reasoning_loss: float
    strategy_loss: float
    temporal_loss: float
    weights: dict[str, float]
    total_loss: float
    total_fidelity: float

    def components(self) -> dict[str, float]:
        return {
            "action": self.action_loss,
            "emotion": self.emotion_loss,
            "value": self.value_loss,
            "reasoning": self.reasoning_loss,
            "strategy": self.strategy_loss,
            "temporal": self.temporal_loss,
        }


def _norm(s: str) -> str:
    return s.strip().lower()


class FidelityScorer:
    """Sections 10-11: multi-dimensional disagreement decomposition.

    Deliberately avoids scoring fidelity with raw text similarity alone.
    Action / value / strategy fidelity use structured, categorical
    comparisons; only reasoning and temporal fidelity fall back to embedding
    similarity (via ``LLMProvider.embed``), which captures paraphrase beyond
    exact string match without depending on any particular provider.
    """

    def __init__(self, llm: LLMProvider, weights: dict[str, float] | None = None):
        self.llm = llm
        self.weights = weights or dict(DEFAULT_WEIGHTS)

    def score(self, human: ResponseRecord, twin: ResponseRecord) -> FidelityResult:
        components = {
            "action": self._action_loss(human, twin),
            "emotion": self._emotion_loss(human, twin),
            "value": self._set_loss(human.values_activated, twin.values_activated),
            "reasoning": self._embedding_loss(human.reasoning_summary, twin.reasoning_summary),
            "strategy": 0.0 if human.communication_strategy == twin.communication_strategy else 1.0,
            "temporal": self._embedding_loss(
                human.likely_followup_action, twin.likely_followup_action
            ),
        }
        total_loss = sum(self.weights[k] * v for k, v in components.items())
        return FidelityResult(
            action_loss=components["action"],
            emotion_loss=components["emotion"],
            value_loss=components["value"],
            reasoning_loss=components["reasoning"],
            strategy_loss=components["strategy"],
            temporal_loss=components["temporal"],
            weights=dict(self.weights),
            total_loss=total_loss,
            total_fidelity=1.0 - total_loss,
        )

    @staticmethod
    def _action_loss(human: ResponseRecord, twin: ResponseRecord) -> float:
        return 0.0 if _norm(human.action_choice) == _norm(twin.action_choice) else 1.0

    @staticmethod
    def _emotion_loss(human: ResponseRecord, twin: ResponseRecord) -> float:
        if not human.emotions or not twin.emotions:
            return 0.0 if not human.emotions and not twin.emotions else 1.0
        h, t = human.emotions[0], twin.emotions[0]
        type_loss = 0.0 if _norm(h.type) == _norm(t.type) else 1.0
        intensity_loss = abs(h.intensity - t.intensity)
        return 0.5 * type_loss + 0.5 * intensity_loss

    @staticmethod
    def _set_loss(a: list[str], b: list[str]) -> float:
        sa, sb = {_norm(x) for x in a}, {_norm(x) for x in b}
        if not sa and not sb:
            return 0.0
        union = sa | sb
        jaccard = len(sa & sb) / len(union) if union else 1.0
        return 1.0 - jaccard

    def _embedding_loss(self, a: str, b: str) -> float:
        if not a and not b:
            return 0.0
        va, vb = self.llm.embed(a or ""), self.llm.embed(b or "")
        sim = max(-1.0, min(1.0, cosine_similarity(va, vb)))
        return 1.0 - (sim + 1.0) / 2.0  # map cosine [-1,1] -> loss in [0,1]
