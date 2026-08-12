"""A fully deterministic, offline LLMProvider.

MockLLMProvider exists so the entire calibration loop -- interview, Twin
prediction, human-vs-Twin comparison, hypothesis updates, held-out
evaluation, resolution curve -- runs end-to-end and is unit-testable without
any API key or network access (spec section 36, "deterministic MockLLM").

IMPORTANT LIMITATION, stated plainly: this is a plumbing mock, not a
language model. It does not perform real natural-language understanding.
It works by parsing small machine-readable markers (``dimension=high`` /
``dimension=low``) that the prompt builders in app/llm/prompts embed into
interview transcripts and human-response text. A real human typing free text
into the Streamlit UI will not produce those markers, so with MockLLM
selected, hypothesis updates from genuine free-form answers will mostly be
generic/low-confidence. To exercise the *full* calibration dynamic (evidence
accumulating -> confidence rising -> Twin fidelity improving) without a real
provider, use ``MockLLMProvider.ground_truth_response`` as a stand-in human,
exactly as tests/ and scripts/run_demo.py do. Swapping in a real LLMProvider
removes this limitation entirely without touching any other layer.
"""

from __future__ import annotations

import hashlib
import re

from app.constants import CORE_DIMENSIONS, DIMENSION_DESCRIPTIONS
from app.llm.base import GenerationConfig, LLMProvider, T
from app.models.enums import StrategyType
from app.models.response import EmotionRating, PredictedContent
from app.models.scenario import Scenario
from app.person_model.schemas import (
    HypothesisDraft,
    InitialPersonModelDraft,
    UpdateProposal,
    UpdateProposalDraft,
)

_KNOWN_TRAIT_RE = re.compile(
    r"-\s*(\w+):\s*(high|low)\s*\(confidence\s*([0-9.]+)\)"
)
_TARGET_DIMS_RE = re.compile(r"TARGET DIMENSIONS:\s*(.+)")
_DIMENSIONS_TO_ASSESS_RE = re.compile(r"DIMENSIONS TO ASSESS:\s*(.+)")
_DIM_MARKER_RE = re.compile(
    r"\b(" + "|".join(CORE_DIMENSIONS) + r")=(high|low)\b"
)

_EMOTION_WORD = {
    ("autonomy_preference", "high"): "determination",
    ("autonomy_preference", "low"): "obligation",
    ("fairness_sensitivity", "high"): "indignation",
    ("fairness_sensitivity", "low"): "acceptance",
    ("conflict_directness", "high"): "frustration",
    ("conflict_directness", "low"): "discomfort",
    ("uncertainty_tolerance", "high"): "calm",
    ("uncertainty_tolerance", "low"): "anxiety",
    ("novelty_preference", "high"): "excitement",
    ("novelty_preference", "low"): "apprehension",
    ("risk_tolerance", "high"): "confidence",
    ("risk_tolerance", "low"): "caution",
}

_GOAL_FOR_DIM = {
    "autonomy_preference": "protect freedom of action",
    "fairness_sensitivity": "ensure equal treatment",
    "conflict_directness": "resolve the disagreement openly",
    "uncertainty_tolerance": "move forward without full information",
    "novelty_preference": "pursue a new experience",
    "risk_tolerance": "capture the upside despite downside risk",
}


def _hash_float(*parts: str) -> float:
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()
    return (int(digest, 16) % 10_000) / 10_000.0


def _label(value: float) -> str:
    return "high" if value >= 0.5 else "low"


class MockLLMProvider(LLMProvider):
    name = "mock"

    def generate(self, prompt: str, config: GenerationConfig | None = None) -> str:
        config = config or GenerationConfig()
        digest = hashlib.sha256(f"{prompt}|{config.seed}".encode()).hexdigest()[:16]
        completion = f"[mock-generation:{digest}]"
        self._log(prompt, completion, config.seed)
        return completion

    def structured_generate(
        self, prompt: str, schema: type[T], config: GenerationConfig | None = None
    ) -> T:
        config = config or GenerationConfig()
        if schema is PredictedContent:
            result = self._fill_predicted_content_from_prompt(prompt)
        elif schema is InitialPersonModelDraft:
            result = self._fill_person_model_draft(prompt)
        elif schema is UpdateProposalDraft:
            result = self._fill_update_proposal(prompt)
        else:
            raise ValueError(f"MockLLMProvider has no filler registered for {schema!r}")
        self._log(prompt, result.model_dump_json(), config.seed)
        return result  # type: ignore[return-value]

    def embed(self, text: str) -> list[float]:
        """Deterministic bag-of-tokens hashing-trick embedding (dim=64).

        This is a legitimate, well-known cheap embedding technique (feature
        hashing), not a special case for this project: cosine similarity
        between two texts naturally reflects shared tokens, including the
        ``dimension=label`` markers, without any bespoke logic.
        """
        dim = 64
        vec = [0.0] * dim
        for token in re.findall(r"[a-z0-9_]+", text.lower()):
            idx = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % dim
            vec[idx] += 1.0
        norm = sum(v * v for v in vec) ** 0.5
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    # -- test/demo-only helper -------------------------------------------------

    def hidden_value(self, participant_id: str, dimension: str) -> float:
        """The deterministic 'ground truth' trait value for a participant.

        Only ever used by ``ground_truth_response`` and tests -- never by
        code standing in for the modeling system itself, otherwise the
        calibration loop would be trivially self-fulfilling.
        """
        return _hash_float(participant_id, dimension)

    def ground_truth_response(
        self, participant_id: str, scenario: Scenario
    ) -> PredictedContent:
        """Simulate what the *real* participant would say, for tests/demos.

        Deterministic given (participant_id, scenario.id): the same
        simulated person answers the same scenario the same way every time,
        which is what makes the resolution-curve tests reproducible.
        """
        dims = scenario.targets_hypotheses or CORE_DIMENSIONS[:1]
        labels = {d: _label(self.hidden_value(participant_id, d)) for d in dims}
        confidences = {d: 0.85 for d in dims}
        # Ground truth always knows its own conflict_directness tendency,
        # regardless of whether this particular scenario targets it.
        conflict_directness_label = _label(self.hidden_value(participant_id, "conflict_directness"))
        return self._build_predicted_content(
            dim_labels=labels,
            dim_confidences=confidences,
            tradeoffs=scenario.value_tradeoffs,
            base_confidence=0.85,
            conflict_directness_label=conflict_directness_label,
        )

    # -- internals ---------------------------------------------------------

    def _fill_predicted_content_from_prompt(self, prompt: str) -> PredictedContent:
        target_dims = self._parse_target_dims(prompt)
        known = self._parse_known_traits(prompt)
        if not target_dims:
            target_dims = CORE_DIMENSIONS[:1]

        labels: dict[str, str] = {}
        confidences: dict[str, float] = {}
        for dim in target_dims:
            if dim in known:
                labels[dim] = known[dim][0]
                confidences[dim] = known[dim][1]
            else:
                labels[dim] = "low"  # uninformative default when nothing is known
                confidences[dim] = 0.35

        avg_conf = sum(confidences.values()) / len(confidences) if confidences else 0.35
        # conflict_directness drives communication_strategy below (see
        # _build_predicted_content). If it happens to be a calibrated known
        # trait, use that; otherwise fall back to the same uninformed
        # default used for any other unknown dimension, rather than a
        # prompt-text hash -- a hash of the whole prompt would flicker
        # whenever unrelated KNOWN TRAITS content changes, which has
        # nothing to do with what this response is actually about.
        conflict_directness_label = known.get("conflict_directness", (None, None))[0]
        return self._build_predicted_content(
            dim_labels=labels,
            dim_confidences=confidences,
            tradeoffs=[],
            base_confidence=avg_conf,
            conflict_directness_label=conflict_directness_label,
            uncertain=not any(d in known for d in target_dims),
        )

    def _build_predicted_content(
        self,
        *,
        dim_labels: dict[str, str],
        dim_confidences: dict[str, float],
        tradeoffs: list[str],
        base_confidence: float,
        conflict_directness_label: str | None = None,
        uncertain: bool = False,
    ) -> PredictedContent:
        # Markers are always emitted: they are simply this mock's own
        # verbose reasoning format, stating the label *it* predicted or
        # simulated -- not a leak of information the responder didn't have.
        # This lets the updater (app/llm/mock_provider._fill_update_proposal)
        # detect agreement/disagreement between human and Twin text alike.
        dims = list(dim_labels)
        primary = dims[0]
        primary_label = dim_labels[primary]

        phrases = [
            f"{'high' if dim_labels[d] == 'high' else 'low'} {DIMENSION_DESCRIPTIONS[d]}"
            for d in dims
        ]
        action_choice = "Chooses the option consistent with " + " and ".join(phrases) + "."

        markers = ", ".join(f"{d}={dim_labels[d]}" for d in dims)
        reasoning = "This is driven by " + ", ".join(phrases) + f". Underlying tendencies: {markers}."

        emotion_word = _EMOTION_WORD.get((primary, primary_label), "concern")
        intensity = max(0.2, min(0.95, dim_confidences.get(primary, base_confidence)))

        if primary == "conflict_directness":
            strategy_directness = primary_label
        else:
            strategy_directness = conflict_directness_label or "low"
        # Deterministic but not prompt-text-dependent: which dimension is
        # primary is enough to pick a stable variant within the pool.
        variant_idx = CORE_DIMENSIONS.index(primary) % 2
        if strategy_directness == "high":
            strategy = [StrategyType.CONFRONTATION, StrategyType.NEGOTIATION][variant_idx]
        else:
            strategy = [StrategyType.COMPROMISE, StrategyType.WITHDRAWAL][variant_idx]

        immediate = f"Acts in a way that is {primary_label} on {primary.replace('_', ' ')}."
        followup = f"Follows up consistent with staying {primary_label} on {primary.replace('_', ' ')}."

        return PredictedContent(
            action_choice=action_choice,
            free_text_response=reasoning,
            emotions=[EmotionRating(type=emotion_word, intensity=intensity)],
            goals_activated=[_GOAL_FOR_DIM[d] for d in dims],
            values_activated=list(dims),
            perceived_tradeoffs=tradeoffs,
            reasoning_summary=reasoning,
            communication_strategy=strategy,
            likely_immediate_action=immediate,
            likely_followup_action=followup,
            confidence=base_confidence,
            uncertainty_notes=(
                "Prediction based on limited evidence; dimension untested for this participant."
                if uncertain
                else ""
            ),
        )

    def _fill_person_model_draft(self, prompt: str) -> InitialPersonModelDraft:
        dims_match = _DIMENSIONS_TO_ASSESS_RE.search(prompt)
        dims = (
            [d.strip() for d in dims_match.group(1).split(",")]
            if dims_match
            else CORE_DIMENSIONS
        )
        markers = _DIM_MARKER_RE.findall(prompt)
        counts: dict[str, dict[str, int]] = {d: {"high": 0, "low": 0} for d in dims}
        for dim, label in markers:
            if dim in counts:
                counts[dim][label] += 1

        drafts: list[HypothesisDraft] = []
        for dim in dims:
            high_n, low_n = counts[dim]["high"], counts[dim]["low"]
            total = high_n + low_n
            if total == 0:
                drafts.append(
                    HypothesisDraft(
                        key=dim,
                        # Deliberately does NOT start with "high"/"low": this is a
                        # placeholder meaning "untested", not a "low" belief, and
                        # _known_traits_block()/_parse_known_traits() rely on that
                        # prefix convention to exclude it from KNOWN TRAITS blocks.
                        value=f"insufficient evidence to assess {DIMENSION_DESCRIPTIONS[dim]}",
                        confidence=0.15,
                        rationale="No interview answers touched this dimension.",
                    )
                )
                continue
            label = "high" if high_n >= low_n else "low"
            confidence = min(0.85, 0.5 + 0.1 * total)
            drafts.append(
                HypothesisDraft(
                    key=dim,
                    value=f"{label} {DIMENSION_DESCRIPTIONS[dim]}",
                    confidence=confidence,
                    rationale=f"Observed in {total} interview answer(s) touching {dim}.",
                )
            )
        return InitialPersonModelDraft(hypotheses=drafts)

    def _fill_update_proposal(self, prompt: str) -> UpdateProposalDraft:
        existing = self._parse_known_traits(prompt, section="EXISTING HYPOTHESES")
        human_section = self._section(prompt, "HUMAN RESPONSE")
        twin_section = self._section(prompt, "TWIN PREDICTION")
        human_markers = dict(_DIM_MARKER_RE.findall(human_section))
        twin_markers = dict(_DIM_MARKER_RE.findall(twin_section))

        proposals: list[UpdateProposal] = []
        for dim, human_label in human_markers.items():
            prev_label, prev_conf = existing.get(dim, (None, 0.2))
            twin_label = twin_markers.get(dim)
            twin_matched = twin_label == human_label

            if prev_label is None:
                proposed_conf = 0.55
                rationale = f"First observed evidence for {dim}: {human_label}."
                is_contra = False
            elif prev_label == human_label:
                proposed_conf = min(0.95, prev_conf + (0.1 if twin_matched else 0.15))
                rationale = (
                    f"New evidence reinforces existing '{prev_label}' hypothesis for {dim}"
                    + (" (Twin prediction matched)." if twin_matched else " (Twin prediction missed; reinforcing from human evidence).")
                )
                is_contra = False
            else:
                proposed_conf = max(0.25, prev_conf - 0.25)
                rationale = (
                    f"New evidence ({human_label}) contradicts prior '{prev_label}' "
                    f"hypothesis for {dim}; lowering confidence and flagging for review."
                )
                is_contra = True

            proposals.append(
                UpdateProposal(
                    key=dim,
                    previous_value=(
                        f"{prev_label} {DIMENSION_DESCRIPTIONS[dim]}" if prev_label else "untested"
                    ),
                    proposed_value=f"{human_label} {DIMENSION_DESCRIPTIONS[dim]}",
                    proposed_confidence=proposed_conf,
                    rationale=rationale,
                    is_contradiction=is_contra,
                )
            )
        return UpdateProposalDraft(proposals=proposals)

    @staticmethod
    def _section(prompt: str, header: str) -> str:
        idx = prompt.find(header)
        if idx == -1:
            return ""
        rest = prompt[idx + len(header):]
        next_headers = re.search(r"\n[A-Z][A-Z _]+:\n", rest)
        return rest[: next_headers.start()] if next_headers else rest

    @classmethod
    def _parse_target_dims(cls, prompt: str) -> list[str]:
        match = _TARGET_DIMS_RE.search(prompt)
        if not match:
            return []
        return [d.strip() for d in match.group(1).split(",") if d.strip()]

    @classmethod
    def _parse_known_traits(
        cls, prompt: str, section: str = "KNOWN TRAITS"
    ) -> dict[str, tuple[str, float]]:
        text = cls._section(prompt, section) or prompt
        out: dict[str, tuple[str, float]] = {}
        for key, label, conf in _KNOWN_TRAIT_RE.findall(text):
            out[key] = (label, float(conf))
        return out
