#!/usr/bin/env python3
"""End-to-end smoke test / demo of the Milestone 1 vertical slice.

Runs entirely offline (MockLLMProvider), using
``MockLLMProvider.ground_truth_response`` as a stand-in human -- see that
method's docstring in app/llm/mock_provider.py for why this is an honest
simplification for a demo/test harness, not a claim about real humans.

Usage: python scripts/run_demo.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.database import repository as repo
from app.llm.mock_provider import MockLLMProvider
from app.models.enums import ReviewDecision, SplitType
from app.person_model.uncertainty import person_model_uncertainty_summary
from app.scenarios.library import get_interview_questions
from app.services.participant_service import ParticipantService


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        llm = MockLLMProvider()
        service = ParticipantService(llm=llm, db_path=str(Path(tmp) / "demo.db"))

        print("== Step 1: create participant ==")
        participant = service.create_participant("Participant 001")
        print(f"  {participant.label} ({participant.id})")

        print("\n== Step 2: initial interview ==")
        questions = get_interview_questions()
        for q in questions:
            predicted = llm.ground_truth_response(participant.id, q)
            service.record_interview_answer(participant.id, q, predicted)
        print(f"  Answered {len(questions)} interview questions.")

        print("\n== Step 3: build initial PersonModel ==")
        model = service.finalize_interview(participant.id)
        summary = person_model_uncertainty_summary(model)
        print(f"  PersonModel v{model.version}: {summary}")

        print("\n== Step 4: Person Map ==")
        for row in service.get_person_map(participant.id):
            print(f"  {row['key']:24s} conf={row['confidence']:.2f}  {row['confidence_label']}")

        print("\n== Step 5: calibration loop (active learning + accept-all) ==")
        for i in range(10):
            scenario = service.next_scenario(participant.id, split=SplitType.CALIBRATION, active=True)
            if scenario is None:
                print("  No more calibration scenarios.")
                break
            round_ = service.start_round(participant.id, scenario)
            human_predicted = llm.ground_truth_response(participant.id, scenario)
            result = service.record_calibration_response(participant.id, round_, human_predicted)
            print(
                f"  Round {i + 1} [{scenario.id}] fidelity={result.comparison.fidelity.total_fidelity:.2f} "
                f"proposals={len(result.comparison.proposals)}"
            )
            for proposal in result.comparison.proposals:
                service.apply_decision(
                    participant.id, scenario, proposal, ReviewDecision.ACCEPT, result.evidence_id
                )

        print("\n== Step 6: held-out evaluation across all held-out splits ==")
        with service._session() as session:
            held_out_scenarios = [
                s
                for split in (SplitType.VALIDATION, SplitType.HIDDEN_TEST, SplitType.OUT_OF_DOMAIN_TEST)
                for s in repo.list_scenarios(session, split=split)
            ]
        for scenario in held_out_scenarios:
            round_ = service.start_round(participant.id, scenario)
            human_predicted = llm.ground_truth_response(participant.id, scenario)
            fidelity = service.record_held_out_response(participant.id, round_, human_predicted)
            print(f"  [{scenario.split.value:20s}] {scenario.id:28s} fidelity={fidelity.total_fidelity:.2f}")

        print("\n== Step 7: resolution curve ==")
        curve = service.resolution_curve(participant.id)
        print(curve.to_string(index=False))

        print("\n== Step 8: research dashboard ==")
        dashboard = service.research_dashboard(participant.id)
        for key, value in dashboard.items():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
