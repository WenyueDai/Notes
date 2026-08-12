from __future__ import annotations

from app.llm.base import LLMProvider
from app.llm.prompts.calibration import build_update_proposal_prompt
from app.models.enums import Domain, HypothesisStatus
from app.models.person import LatentHypothesis, PersonModel
from app.models.response import ResponseRecord
from app.models.scenario import Scenario
from app.person_model.schemas import UpdateProposal, UpdateProposalDraft


def propose_updates(
    llm: LLMProvider,
    person_model: PersonModel,
    scenario: Scenario,
    human: ResponseRecord,
    twin: ResponseRecord,
) -> list[UpdateProposal]:
    """Layer 6, Calibration Engine: decompose disagreement into proposed updates.

    Proposals are never auto-applied -- section 5 step 8 requires the
    participant to accept/edit/reject each one (see ``apply_proposal`` and
    app/calibration/engine.py).
    """
    prompt = build_update_proposal_prompt(person_model, scenario, human, twin)
    draft: UpdateProposalDraft = llm.structured_generate(prompt, UpdateProposalDraft)
    return draft.proposals


def apply_proposal(
    person_model: PersonModel,
    proposal: UpdateProposal,
    *,
    decision_value: str | None,
    status: HypothesisStatus,
    observed_domain: Domain,
    evidence_ids: list[str],
) -> PersonModel:
    """Apply an ACCEPTed or EDITed proposal, producing the next PersonModel version.

    Never mutates ``person_model`` in place: PersonModel(t) must remain
    inspectable and old versions must never be silently overwritten
    (spec section 30). The caller (repository layer) is responsible for
    persisting this new version alongside, not instead of, prior ones.
    """
    existing = person_model.hypotheses.get(proposal.key)
    value = decision_value if decision_value is not None else proposal.proposed_value

    contexts_observed = list(existing.contexts_observed) if existing else []
    if observed_domain not in contexts_observed:
        contexts_observed.append(observed_domain)
    contexts_untested = [d for d in Domain if d not in contexts_observed]

    supporting = list(existing.supporting_evidence) if existing else []
    contradicting = list(existing.contradicting_evidence) if existing else []
    target = contradicting if proposal.is_contradiction else supporting
    target.extend(e for e in evidence_ids if e not in target)

    hyp = LatentHypothesis(
        key=proposal.key,
        value=value,
        confidence=proposal.proposed_confidence,
        supporting_evidence=supporting,
        contradicting_evidence=contradicting,
        contexts_observed=contexts_observed,
        contexts_untested=contexts_untested,
        provenance=proposal.rationale,
        status=status,
    )
    return person_model.with_hypothesis(hyp)
