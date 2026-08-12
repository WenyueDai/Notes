from __future__ import annotations

from uuid import uuid4

from pydantic import BaseModel, Field

from app.models.enums import Domain, SplitType


class Scenario(BaseModel):
    """A situation presented to both the participant and the Twin.

    ``targets_hypotheses`` names the core dimensions (see app/constants.py)
    this scenario is designed to discriminate between -- this operationalizes
    "value-collision scenarios" (spec section 7) and gives the active-learning
    scenario selector (app/calibration/active_learning.py) something concrete
    to rank.
    """

    id: str = Field(default_factory=lambda: uuid4().hex[:12])
    prompt: str
    domain: Domain
    split: SplitType
    is_interview_question: bool = False
    value_tradeoffs: list[str] = Field(default_factory=list)
    targets_hypotheses: list[str] = Field(default_factory=list)
    ask_why: bool = True
