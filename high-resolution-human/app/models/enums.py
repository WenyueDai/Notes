from __future__ import annotations

from enum import Enum


class Domain(str, Enum):
    GENERAL = "general"
    WORK = "work"
    MONEY = "money"
    FRIENDSHIP = "friendship"
    DAILY = "daily"
    ROMANTIC_CONFLICT = "romantic_conflict"
    CAREGIVING = "caregiving"
    RELOCATION = "relocation"
    ETHICAL_DILEMMA = "ethical_dilemma"
    FAMILY = "family"
    SOCIAL = "social"
    INTIMACY = "intimacy"
    IDENTITY = "identity"
    CRISIS = "crisis"
    LIFE_DESIGN = "life_design"
    ROUTINE = "routine"


class SplitType(str, Enum):
    CALIBRATION = "calibration"
    VALIDATION = "validation"
    HIDDEN_TEST = "hidden_test"
    OUT_OF_DOMAIN_TEST = "out_of_domain_test"


class ResponderType(str, Enum):
    HUMAN = "human"
    TWIN = "twin"
    BASELINE_A_GENERIC = "baseline_a_generic"
    BASELINE_B_DEMOGRAPHIC = "baseline_b_demographic"
    BASELINE_C_QUESTIONNAIRE = "baseline_c_questionnaire"
    BASELINE_D_BIOGRAPHY = "baseline_d_biography"


class ReviewDecision(str, Enum):
    ACCEPT = "accept"
    EDIT = "edit"
    REJECT = "reject"
    CONTEXT_DEPENDENT = "context_dependent"


class HypothesisStatus(str, Enum):
    ACTIVE = "active"
    EDITED = "edited"
    REJECTED = "rejected"
    CONTEXT_DEPENDENT = "context_dependent"


class StrategyType(str, Enum):
    CONFRONTATION = "confrontation"
    NEGOTIATION = "negotiation"
    WITHDRAWAL = "withdrawal"
    COMPROMISE = "compromise"
    HUMOR = "humor"
    DELAYING = "delaying"
    INDEPENDENT_ACTION = "independent_action"
    SEEKING_REASSURANCE = "seeking_reassurance"
    OTHER = "other"


class EvidenceSource(str, Enum):
    INTERVIEW = "interview"
    CALIBRATION_RESPONSE = "calibration_response"
    CORRECTION = "correction"
    OBSERVATION = "observation"


class ConfidenceLevel(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
