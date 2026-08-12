from __future__ import annotations

from sqlalchemy.orm import Session

from app.database.repository import (
    get_latest_person_model,
    list_corrections,
    list_evidence,
    list_fidelity_results,
    list_responses,
)
from app.models.enums import ResponderType
from app.person_model.uncertainty import person_model_uncertainty_summary


def research_dashboard(session: Session, participant_id: str) -> dict:
    """Section 41: the research-mode summary view."""
    model = get_latest_person_model(session, participant_id)
    evidence = list_evidence(session, participant_id)
    corrections = list_corrections(session, participant_id)
    responses = list_responses(session, participant_id)
    fidelity_rows = list_fidelity_results(session, participant_id)

    observations_by_source: dict[str, int] = {}
    for e in evidence:
        observations_by_source[e.source.value] = observations_by_source.get(e.source.value, 0) + 1

    contradiction_count = (
        sum(1 for h in model.hypotheses.values() if h.contradicting_evidence) if model else 0
    )

    held_out = [r for r in fidelity_rows if r["split"] != "calibration"]
    held_out_fidelity_mean = (
        sum(r["total_fidelity"] for r in held_out) / len(held_out) if held_out else None
    )
    calibration_rounds_completed = sum(1 for r in fidelity_rows if r["split"] == "calibration")

    return {
        "total_observations": len(evidence),
        "observations_by_source": observations_by_source,
        "total_responses": len(responses),
        "n_corrections": len(corrections),
        "hypotheses": person_model_uncertainty_summary(model) if model else None,
        "contradiction_count": contradiction_count,
        "held_out_fidelity_mean": held_out_fidelity_mean,
        "calibration_rounds_completed": calibration_rounds_completed,
        "scenario_coverage": {
            r.value: sum(1 for resp in responses if resp.responder_type == r) for r in ResponderType
        },
    }
