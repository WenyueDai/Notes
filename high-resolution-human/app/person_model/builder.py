from __future__ import annotations

from app.llm.base import LLMProvider
from app.llm.prompts.person_model import build_initial_person_model_prompt
from app.models.enums import Domain, EvidenceSource, HypothesisStatus
from app.models.evidence import Evidence
from app.models.person import LatentHypothesis, PersonModel
from app.models.response import ResponseRecord
from app.person_model.schemas import InitialPersonModelDraft


def build_initial_person_model(
    llm: LLMProvider,
    participant_id: str,
    interview_responses: list[ResponseRecord],
) -> tuple[PersonModel, list[Evidence]]:
    """Section 38, step 3: infer a structured, low-resolution PersonModel.

    Returns the PersonModel plus one Evidence record per interview answer, so
    the evidence store has provenance from the very first observation.
    """
    prompt = build_initial_person_model_prompt(participant_id, interview_responses)
    draft: InitialPersonModelDraft = llm.structured_generate(prompt, InitialPersonModelDraft)

    evidence: list[Evidence] = [
        Evidence(
            participant_id=participant_id,
            scenario_id=r.scenario_id,
            source=EvidenceSource.INTERVIEW,
            content=r.free_text_response or r.reasoning_summary,
            interpretation="Raw interview answer, prior to hypothesis synthesis.",
            provenance="initial_interview",
        )
        for r in interview_responses
    ]
    evidence_ids = [e.id for e in evidence]

    model = PersonModel(participant_id=participant_id, version=0)
    for draft_hyp in draft.hypotheses:
        observed = [Domain.GENERAL] if draft_hyp.confidence > 0.2 else []
        hyp = LatentHypothesis(
            key=draft_hyp.key,
            value=draft_hyp.value,
            confidence=draft_hyp.confidence,
            provenance=f"initial_interview: {draft_hyp.rationale}",
            status=HypothesisStatus.ACTIVE,
            contexts_observed=observed,
            contexts_untested=[d for d in Domain if d not in observed],
            supporting_evidence=evidence_ids,
        )
        model.hypotheses[hyp.key] = hyp
    return model, evidence
