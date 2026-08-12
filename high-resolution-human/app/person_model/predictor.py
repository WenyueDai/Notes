from __future__ import annotations

from app.llm.base import LLMProvider
from app.llm.prompts.twin_prediction import build_twin_prediction_prompt
from app.models.enums import ResponderType
from app.models.evidence import Evidence
from app.models.person import PersonModel
from app.models.response import PredictedContent, ResponseRecord
from app.models.scenario import Scenario


def predict_twin_response(
    llm: LLMProvider,
    person_model: PersonModel,
    scenario: Scenario,
    relevant_evidence: list[Evidence],
) -> ResponseRecord:
    """Layer 5, Twin Agent: predict the participant's response.

    The caller MUST treat this prediction as frozen and persist/display it
    before the human's real answer is requested (spec section 5: "The Twin
    must always make its prediction before seeing the human answer").
    app/calibration/engine.py enforces that ordering at the call-site level.
    """
    prompt = build_twin_prediction_prompt(person_model, scenario, relevant_evidence)
    predicted: PredictedContent = llm.structured_generate(prompt, PredictedContent)
    return ResponseRecord.from_predicted(
        predicted,
        scenario_id=scenario.id,
        participant_id=person_model.participant_id,
        responder_type=ResponderType.TWIN,
    )
