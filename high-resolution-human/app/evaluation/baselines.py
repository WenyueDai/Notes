"""Section 14: the full model must be compared against simpler alternatives,
never assumed to win.

Each baseline builds a differently-shaped prompt context; only Model E
(``model_e_calibrated``) uses the structured, iteratively-updated
PersonModel + retrieved evidence. All five call the same
``PredictedContent`` schema through the same ``LLMProvider``, so a fidelity
comparison between them is apples-to-apples.

Honest limitation: under MockLLMProvider (see app/llm/mock_provider.py),
baselines B/C/D inject free-form context text that the mock cannot actually
read (it only parses the ``dimension=label`` markers and the specific
``KNOWN TRAITS`` / ``TARGET DIMENSIONS`` headers Model E's prompt uses), so
under the mock, A/B/C/D collapse to statistically the same "no usable
signal" behavior. That is itself a real, reportable finding: it isolates the
gain from *structured, calibrated* evidence rather than from context volume.
A real LLMProvider will differentiate B/C/D from A more than the mock can.
See docs/evaluation.md.
"""

from __future__ import annotations

from app.calibration.scorer import FidelityResult, FidelityScorer
from app.llm.base import LLMProvider
from app.llm.prompts.twin_prediction import build_twin_prediction_prompt
from app.models.enums import ResponderType
from app.models.evidence import Evidence
from app.models.person import Participant, PersonModel
from app.models.response import PredictedContent, ResponseRecord
from app.models.scenario import Scenario


def _predict(
    llm: LLMProvider,
    prompt: str,
    scenario: Scenario,
    participant_id: str,
    responder_type: ResponderType,
) -> ResponseRecord:
    predicted: PredictedContent = llm.structured_generate(prompt, PredictedContent)
    return ResponseRecord.from_predicted(
        predicted,
        scenario_id=scenario.id,
        participant_id=participant_id,
        responder_type=responder_type,
    )


def baseline_a_generic(llm: LLMProvider, participant_id: str, scenario: Scenario) -> ResponseRecord:
    """No participant information at all."""
    empty_model = PersonModel(participant_id=participant_id, version=-1)
    prompt = build_twin_prediction_prompt(empty_model, scenario, [])
    return _predict(llm, prompt, scenario, participant_id, ResponderType.BASELINE_A_GENERIC)


def baseline_b_demographic(
    llm: LLMProvider, participant_id: str, life_context: str, scenario: Scenario
) -> ResponseRecord:
    """A short demographic/context blurb -- not structured, uncalibrated."""
    prompt = (
        "PARTICIPANT CONTEXT (demographic profile only, no calibration history):\n"
        f"{life_context or '(no demographic information provided)'}\n\n"
        f"SCENARIO:\n{scenario.prompt}\n\n"
        f"TARGET DIMENSIONS: {', '.join(scenario.targets_hypotheses) or '(unspecified)'}\n"
    )
    return _predict(llm, prompt, scenario, participant_id, ResponderType.BASELINE_B_DEMOGRAPHIC)


def baseline_c_questionnaire(
    llm: LLMProvider, participant_id: str, questionnaire_summary: str, scenario: Scenario
) -> ResponseRecord:
    """A static personality-questionnaire-style summary, never updated by evidence."""
    prompt = (
        "PARTICIPANT CONTEXT (static personality questionnaire, never updated):\n"
        f"{questionnaire_summary}\n\n"
        f"SCENARIO:\n{scenario.prompt}\n\n"
        f"TARGET DIMENSIONS: {', '.join(scenario.targets_hypotheses) or '(unspecified)'}\n"
    )
    return _predict(llm, prompt, scenario, participant_id, ResponderType.BASELINE_C_QUESTIONNAIRE)


def baseline_d_biography(
    llm: LLMProvider, participant_id: str, biography: str, scenario: Scenario
) -> ResponseRecord:
    """A long static biography placed directly in the prompt, never updated."""
    prompt = (
        "PARTICIPANT CONTEXT (long-form static biography, never updated by calibration):\n"
        f"{biography}\n\n"
        f"SCENARIO:\n{scenario.prompt}\n\n"
        f"TARGET DIMENSIONS: {', '.join(scenario.targets_hypotheses) or '(unspecified)'}\n"
    )
    return _predict(llm, prompt, scenario, participant_id, ResponderType.BASELINE_D_BIOGRAPHY)


def model_e_calibrated(
    llm: LLMProvider,
    person_model: PersonModel,
    scenario: Scenario,
    relevant_evidence: list[Evidence],
) -> ResponseRecord:
    """Model E: the evidence-driven, iteratively calibrated PersonModel."""
    prompt = build_twin_prediction_prompt(person_model, scenario, relevant_evidence)
    return _predict(llm, prompt, scenario, person_model.participant_id, ResponderType.TWIN)


def build_static_biography(interview_responses: list[ResponseRecord]) -> str:
    return "\n\n".join(
        f"Q ({r.scenario_id}):\nA: {r.free_text_response or r.reasoning_summary}"
        for r in interview_responses
    )


def build_static_questionnaire_summary(interview_responses: list[ResponseRecord]) -> str:
    """A short, static, trait-like summary -- deliberately not conditional rules,
    to keep it a meaningfully different baseline from Model E's PersonModel."""
    snippets = [
        (r.free_text_response or r.reasoning_summary)[:80] for r in interview_responses[:5]
    ]
    return " ".join(snippets)


def run_baseline_comparison(
    llm: LLMProvider,
    scorer: FidelityScorer,
    person_model: PersonModel,
    participant: Participant,
    interview_responses: list[ResponseRecord],
    scenario: Scenario,
    human_response: ResponseRecord,
    relevant_evidence: list[Evidence],
) -> dict[str, FidelityResult]:
    """Section 14: score every baseline plus Model E against the same held-out answer."""
    bio = build_static_biography(interview_responses)
    questionnaire = build_static_questionnaire_summary(interview_responses)

    predictions = {
        "baseline_a_generic": baseline_a_generic(llm, participant.id, scenario),
        "baseline_b_demographic": baseline_b_demographic(
            llm, participant.id, participant.life_context, scenario
        ),
        "baseline_c_questionnaire": baseline_c_questionnaire(
            llm, participant.id, questionnaire, scenario
        ),
        "baseline_d_biography": baseline_d_biography(llm, participant.id, bio, scenario),
        "model_e_calibrated": model_e_calibrated(llm, person_model, scenario, relevant_evidence),
    }
    return {name: scorer.score(human_response, resp) for name, resp in predictions.items()}
