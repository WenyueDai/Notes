"""LLM output schemas for the person-model layer.

These are separate from app.models.person.LatentHypothesis because the LLM
should never be trusted to invent ids, timestamps, or evidence pointers --
only content. app/person_model/builder.py and updater.py translate these
drafts into real LatentHypothesis objects with proper provenance.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class HypothesisDraft(BaseModel):
    key: str
    value: str
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = ""


class InitialPersonModelDraft(BaseModel):
    hypotheses: list[HypothesisDraft] = Field(default_factory=list)


class UpdateProposal(BaseModel):
    key: str
    previous_value: str
    proposed_value: str
    proposed_confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = ""
    is_contradiction: bool = False


class UpdateProposalDraft(BaseModel):
    proposals: list[UpdateProposal] = Field(default_factory=list)
