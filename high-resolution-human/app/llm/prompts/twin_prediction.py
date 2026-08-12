from __future__ import annotations

from app.models.evidence import Evidence
from app.models.person import PersonModel
from app.models.scenario import Scenario


def _known_traits_block(person_model: PersonModel) -> str:
    lines = []
    for h in person_model.active_hypotheses().values():
        if h.value.startswith("high"):
            label = "high"
        elif h.value.startswith("low"):
            label = "low"
        else:
            continue
        lines.append(f"- {h.key}: {label} (confidence {h.confidence:.2f})")
    return "\n".join(lines) if lines else "(no calibrated traits yet)"


def build_twin_prediction_prompt(
    person_model: PersonModel, scenario: Scenario, relevant_evidence: list[Evidence]
) -> str:
    """Layer 5 Twin Agent prompt.

    Must be built and answered BEFORE the human's real response is shown to
    the caller -- see app/calibration/engine.py, which enforces this
    ordering rather than trusting the prompt alone.
    """
    evidence_block = "\n".join(f"- {e.content}" for e in relevant_evidence) or "(none)"
    targets = (
        ", ".join(scenario.targets_hypotheses) if scenario.targets_hypotheses else "(unspecified)"
    )
    return (
        "You are the participant's Digital Twin. Predict how the participant "
        "would actually respond to the scenario below, using ONLY the known "
        "traits and evidence provided below -- do not assume anything you "
        "were not given.\n\n"
        f"SCENARIO:\n{scenario.prompt}\n\n"
        f"TARGET DIMENSIONS: {targets}\n\n"
        f"KNOWN TRAITS:\n{_known_traits_block(person_model)}\n\n"
        f"RELEVANT EVIDENCE:\n{evidence_block}\n"
    )
