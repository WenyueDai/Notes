from __future__ import annotations

import hashlib

from app.calibration.active_learning import select_next_scenario
from app.models.enums import SplitType
from app.models.person import PersonModel
from app.models.scenario import Scenario


def next_scenario_active(
    person_model: PersonModel,
    candidates: list[Scenario],
    used_scenario_ids: set[str],
    split: SplitType = SplitType.CALIBRATION,
) -> Scenario | None:
    """Uncertainty-driven selection (spec section 5 step 10)."""
    return select_next_scenario(person_model, candidates, used_scenario_ids, split)


def next_scenario_random(
    candidates: list[Scenario],
    used_scenario_ids: set[str],
    split: SplitType,
    participant_id: str,
    round_index: int,
) -> Scenario | None:
    """Deterministic-but-uninformed selection, for the RQ5 active-vs-random comparison.

    Uses a stable hash rather than the stdlib ``random`` module so that
    re-running the same participant through the same round produces the same
    scenario, keeping evaluation runs reproducible.
    """
    pool = sorted(
        (s for s in candidates if s.split == split and s.id not in used_scenario_ids),
        key=lambda s: s.id,
    )
    if not pool:
        return None
    digest = hashlib.sha256(f"{participant_id}:{split}:{round_index}".encode()).hexdigest()
    idx = int(digest, 16) % len(pool)
    return pool[idx]
