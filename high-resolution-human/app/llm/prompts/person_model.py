from __future__ import annotations

from app.constants import CORE_DIMENSIONS, DIMENSION_DESCRIPTIONS
from app.models.response import ResponseRecord


def build_initial_person_model_prompt(
    participant_id: str, interview_responses: list[ResponseRecord]
) -> str:
    """Layer 2 builder prompt: synthesize an initial PersonModel from an interview."""
    dims_line = ", ".join(CORE_DIMENSIONS)
    dim_glossary = "\n".join(f"- {d}: {desc}" for d, desc in DIMENSION_DESCRIPTIONS.items())
    transcript = "\n\n".join(
        f"Q ({r.scenario_id}):\nA: {r.free_text_response or r.reasoning_summary}"
        for r in interview_responses
    )
    return (
        "You are building an initial, low-resolution PersonModel from an "
        "interview transcript. For each dimension below, propose a "
        "hypothesis with a confidence in [0,1] and a short rationale grounded "
        "only in the transcript. If a dimension was never touched, say so "
        "explicitly and assign low confidence rather than guessing.\n\n"
        f"PARTICIPANT: {participant_id}\n\n"
        f"DIMENSIONS TO ASSESS: {dims_line}\n\n"
        f"DIMENSION GLOSSARY:\n{dim_glossary}\n\n"
        f"INTERVIEW TRANSCRIPT:\n{transcript}\n"
    )
