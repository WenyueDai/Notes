from __future__ import annotations

import pandas as pd
from sqlalchemy.orm import Session

from app.calibration.scorer import FidelityResult
from app.database.repository import list_fidelity_results

_FIDELITY_COLUMNS = [
    "scenario_id",
    "action_loss",
    "emotion_loss",
    "value_loss",
    "reasoning_loss",
    "strategy_loss",
    "temporal_loss",
    "total_loss",
    "total_fidelity",
    "calibration_observation_count",
    "split",
    "timestamp",
]


def fidelity_history(session: Session, participant_id: str) -> pd.DataFrame:
    rows = list_fidelity_results(session, participant_id)
    if not rows:
        return pd.DataFrame(columns=_FIDELITY_COLUMNS)
    return pd.DataFrame(rows)


def resolution_curve(session: Session, participant_id: str) -> pd.DataFrame:
    """Section 42: x = # calibration observations so far, y = held-out fidelity.

    Held-out means every split except "calibration" itself -- validation,
    hidden_test, and out_of_domain_test all count, since all three answer
    "does the model predict this participant on data it hasn't seen."
    """
    df = fidelity_history(session, participant_id)
    if df.empty:
        return df
    held_out = df[df["split"] != "calibration"]
    return held_out.sort_values("calibration_observation_count")


def domain_resolution_curves(session: Session, participant_id: str) -> dict[str, pd.DataFrame]:
    df = resolution_curve(session, participant_id)
    if df.empty:
        return {}
    return {split: group for split, group in df.groupby("split")}


def aggregate_baseline_results(
    results_per_scenario: list[dict[str, FidelityResult]],
) -> pd.DataFrame:
    """Section 14/41: mean held-out fidelity per baseline, across scenarios."""
    records = [
        {"baseline": name, "total_fidelity": fidelity.total_fidelity}
        for scenario_results in results_per_scenario
        for name, fidelity in scenario_results.items()
    ]
    if not records:
        return pd.DataFrame(columns=["baseline", "mean_fidelity", "n"])
    df = pd.DataFrame(records)
    out = df.groupby("baseline")["total_fidelity"].agg(["mean", "count"]).reset_index()
    return out.rename(columns={"mean": "mean_fidelity", "count": "n"})
