from __future__ import annotations

from app.llm.prompts.twin_prediction import _known_traits_block
from app.models.person import PersonModel
from app.models.response import ResponseRecord
from app.models.scenario import Scenario


def build_update_proposal_prompt(
    person_model: PersonModel,
    scenario: Scenario,
    human: ResponseRecord,
    twin: ResponseRecord,
) -> str:
    """Layer 6 Calibration Engine prompt: decompose disagreement, propose updates."""
    return (
        "Compare the participant's real answer to the Twin's frozen prediction, "
        "made before the real answer was known, and propose PersonModel updates. "
        "Only propose an update where the human response provides genuine new "
        "evidence about a dimension.\n\n"
        f"SCENARIO:\n{scenario.prompt}\n\n"
        f"EXISTING HYPOTHESES:\n{_known_traits_block(person_model)}\n\n"
        f"HUMAN RESPONSE:\n{human.reasoning_summary or human.free_text_response}\n\n"
        f"TWIN PREDICTION:\n{twin.reasoning_summary or twin.free_text_response}\n"
    )
