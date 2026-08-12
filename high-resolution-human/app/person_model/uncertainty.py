from __future__ import annotations

from app.models.enums import ConfidenceLevel
from app.models.person import LatentHypothesis, PersonModel


def confidence_level(hypothesis: LatentHypothesis) -> ConfidenceLevel:
    """Section 32: map a raw confidence score plus evidence breadth to a coarse label.

    HIGH requires both a high confidence score *and* multi-domain evidence --
    a single-domain hypothesis is capped at MEDIUM regardless of its raw
    confidence, matching the spec's own example ("observed several times but
    only in low-stakes contexts" -> MEDIUM, not HIGH).
    """
    breadth = len(hypothesis.contexts_observed)
    if hypothesis.confidence >= 0.75 and breadth >= 3:
        return ConfidenceLevel.HIGH
    if hypothesis.confidence >= 0.4:
        return ConfidenceLevel.MEDIUM
    return ConfidenceLevel.LOW


def confidence_label(hypothesis: LatentHypothesis) -> str:
    level = confidence_level(hypothesis)
    breadth = len(hypothesis.contexts_observed)
    if level == ConfidenceLevel.HIGH:
        return f"HIGH CONFIDENCE — pattern observed across {breadth} domains."
    if level == ConfidenceLevel.MEDIUM:
        return (
            f"MEDIUM CONFIDENCE — observed in {breadth} domain(s) so far; "
            "additional contexts would sharpen this."
        )
    return "LOW CONFIDENCE — domain has not been sufficiently tested."


def person_model_uncertainty_summary(person_model: PersonModel) -> dict:
    """Section 41 research-dashboard input: coarse uncertainty rollup."""
    active = person_model.active_hypotheses()
    if not active:
        return {
            "overall": ConfidenceLevel.LOW,
            "n_hypotheses": 0,
            "n_high": 0,
            "n_medium": 0,
            "n_low": 0,
        }
    counts = {ConfidenceLevel.HIGH: 0, ConfidenceLevel.MEDIUM: 0, ConfidenceLevel.LOW: 0}
    for h in active.values():
        counts[confidence_level(h)] += 1

    if counts[ConfidenceLevel.LOW] > len(active) / 2:
        overall = ConfidenceLevel.LOW
    elif counts[ConfidenceLevel.HIGH] >= len(active) / 2:
        overall = ConfidenceLevel.HIGH
    else:
        overall = ConfidenceLevel.MEDIUM

    return {
        "overall": overall,
        "n_hypotheses": len(active),
        "n_high": counts[ConfidenceLevel.HIGH],
        "n_medium": counts[ConfidenceLevel.MEDIUM],
        "n_low": counts[ConfidenceLevel.LOW],
    }
