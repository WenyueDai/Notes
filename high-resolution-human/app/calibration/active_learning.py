from __future__ import annotations

from app.constants import CORE_DIMENSIONS
from app.models.enums import ConfidenceLevel, SplitType
from app.models.person import PersonModel
from app.models.scenario import Scenario
from app.person_model.uncertainty import confidence_level

_RANK = {ConfidenceLevel.LOW: 1.0, ConfidenceLevel.MEDIUM: 2.0, ConfidenceLevel.HIGH: 3.0}


def rank_uncertain_dimensions(person_model: PersonModel) -> list[str]:
    """Least-understood dimensions first: untested, then LOW, then MEDIUM/HIGH."""
    active = person_model.active_hypotheses()
    scored: list[tuple[float, str]] = []
    for dim in CORE_DIMENSIONS:
        if dim not in active:
            scored.append((0.0, dim))  # completely untested is maximally informative
            continue
        scored.append((_RANK[confidence_level(active[dim])], dim))
    scored.sort(key=lambda pair: pair[0])
    return [dim for _, dim in scored]


def select_next_scenario(
    person_model: PersonModel,
    candidates: list[Scenario],
    used_scenario_ids: set[str],
    split: SplitType = SplitType.CALIBRATION,
) -> Scenario | None:
    """Layer 7, simplified for Milestone 1 (section 5 step 10 / RQ5 groundwork).

    Picks the scenario in ``split`` whose targeted dimension is currently
    least understood, rather than sampling randomly. This is *informative
    selection from a fixed bank*, not the full discriminative-scenario
    *generator* described in section 6 (which would synthesize a novel
    scenario to split two competing hypotheses) -- that generator is
    Milestone 3 scope. Returns ``None`` when the split is exhausted.
    """
    pool = [s for s in candidates if s.split == split and s.id not in used_scenario_ids]
    if not pool:
        return None

    priority = {dim: rank for rank, dim in enumerate(rank_uncertain_dimensions(person_model))}
    worst_rank = len(priority)

    def scenario_priority(s: Scenario) -> int:
        if not s.targets_hypotheses:
            return worst_rank
        return min(priority.get(d, worst_rank) for d in s.targets_hypotheses)

    pool.sort(key=scenario_priority)
    return pool[0]
