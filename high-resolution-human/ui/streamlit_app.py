"""Milestone 1 UI (spec section 38, steps 1-6).

Run with: streamlit run ui/streamlit_app.py

Every free-text answer box is the participant's real, unstructured
response -- nothing here is auto-filled. The one MockLLM-specific detail is
the "which best describes your answer" radio button next to each scenario's
targeted dimension: it lets the participant directly state their own
position on that dimension, which is folded into the stored reasoning text
as a plain sentence. That sentence is what MockLLMProvider's calibration
loop parses (see app/llm/mock_provider.py's module docstring) -- with a real
LLMProvider that sentence would simply be read like any other reasoning
text.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.constants import DIMENSION_DESCRIPTIONS
from app.llm.mock_provider import MockLLMProvider
from app.models.enums import ReviewDecision, SplitType, StrategyType
from app.models.response import EmotionRating, PredictedContent
from app.models.scenario import Scenario
from app.services.participant_service import ParticipantService

st.set_page_config(page_title="High-Resolution Human", layout="wide")


@st.cache_resource
def get_service() -> ParticipantService:
    return ParticipantService(llm=MockLLMProvider())


def render_human_answer_form(scenario: Scenario, key_prefix: str) -> PredictedContent | None:
    st.markdown(f"**Scenario:** {scenario.prompt}")
    dim = scenario.targets_hypotheses[0] if scenario.targets_hypotheses else None

    # Every widget key includes scenario.id -- otherwise Streamlit's
    # per-key widget state would carry an answer over from one scenario to
    # the next (the form itself resets on submit, but bare widget state
    # keyed only by key_prefix would not).
    k = f"{key_prefix}_{scenario.id}"

    with st.form(key=f"{k}_form"):
        action_choice = st.text_input("What would you actually do?", key=f"{k}_action")
        free_text = st.text_area("Why? (your real reasoning)", key=f"{k}_why")

        label = None
        if dim:
            st.caption(
                f"This scenario probes **{dim.replace('_', ' ')}** — {DIMENSION_DESCRIPTIONS[dim]}"
            )
            label = st.radio(
                "Which best matches your own answer above?",
                options=["high", "low"],
                format_func=lambda v: f"{v}: {DIMENSION_DESCRIPTIONS[dim]}",
                key=f"{k}_label",
                horizontal=True,
            )

        col1, col2 = st.columns(2)
        with col1:
            emotion_type = st.text_input("Main emotion", value="concern", key=f"{k}_emo")
            strategy = st.selectbox(
                "Communication strategy",
                options=[s.value for s in StrategyType],
                key=f"{k}_strategy",
            )
        with col2:
            intensity = st.slider("Emotion intensity", 0.0, 1.0, 0.5, key=f"{k}_int")
            confidence = st.slider(
                "How confident are you in this answer?", 0.0, 1.0, 0.8, key=f"{k}_conf"
            )
        immediate = st.text_input("Likely immediate action", key=f"{k}_imm")
        followup = st.text_input("Likely follow-up action", key=f"{k}_fup")
        submitted = st.form_submit_button("Submit answer")

    if not submitted:
        return None
    if not action_choice or not free_text:
        st.warning("Please fill in both what you'd do and why.")
        return None

    reasoning = free_text
    values_activated: list[str] = []
    if dim and label:
        reasoning = f"{free_text} Underlying tendencies: {dim}={label}."
        values_activated = [dim]

    return PredictedContent(
        action_choice=action_choice,
        free_text_response=free_text,
        emotions=[EmotionRating(type=emotion_type or "concern", intensity=intensity)],
        goals_activated=[],
        values_activated=values_activated,
        perceived_tradeoffs=list(scenario.value_tradeoffs),
        reasoning_summary=reasoning,
        communication_strategy=strategy,
        likely_immediate_action=immediate,
        likely_followup_action=followup,
        confidence=confidence,
        uncertainty_notes="",
    )


service = get_service()

st.title("High-Resolution Human — Milestone 1")
st.caption(
    "Build a model of yourself. Test whether the model can predict you. "
    "Find where the model is wrong. These are model estimates, not "
    "psychological test scores, and prediction on data the model has "
    "already seen proves nothing -- see the Blind Evaluation tab."
)

with st.sidebar:
    st.header("Participant")
    participants = service.list_participants()
    labels = {p.label: p.id for p in participants}
    choice = st.selectbox("Select participant", ["<new participant>"] + list(labels.keys()))
    if choice == "<new participant>":
        new_label = st.text_input(
            "New participant label", value=f"Participant {len(participants) + 1:03d}"
        )
        life_context = st.text_area("Life context (optional)")
        if st.button("Create participant") and new_label:
            p = service.create_participant(new_label, life_context)
            st.session_state["participant_id"] = p.id
            st.rerun()
        st.stop()
    else:
        st.session_state["participant_id"] = labels[choice]

participant_id = st.session_state.get("participant_id")
if not participant_id:
    st.info("Create or select a participant in the sidebar to begin.")
    st.stop()

participant = service.get_participant(participant_id)
st.sidebar.success(f"Active: {participant.label}")
st.sidebar.caption(
    "Labeled as: **this participant's own Digital Twin** (self-reported)."
    if participant.is_self_reported
    else "Labeled as: **someone else's model of this participant** (not self-reported)."
)

tabs = st.tabs(
    [
        "1. Interview",
        "2. Person Map",
        "3. Calibration Lab",
        "4. Blind Evaluation",
        "5. Research Dashboard",
        "6. Data & Privacy",
    ]
)

# -- 1. Interview -------------------------------------------------------

with tabs[0]:
    st.subheader("Initial interview")
    st.caption("~20 high-information questions build a low-resolution starting PersonModel.")
    questions = service.get_interview_questions()
    answered = service.answered_scenario_ids(participant_id)
    remaining = [q for q in questions if q.id not in answered]

    st.progress((len(questions) - len(remaining)) / len(questions))

    if remaining:
        q = remaining[0]
        st.write(f"Question {len(questions) - len(remaining) + 1} of {len(questions)}")
        predicted = render_human_answer_form(q, key_prefix="interview")
        if predicted:
            service.record_interview_answer(participant_id, q, predicted)
            st.rerun()
    elif service.get_person_model(participant_id) is None:
        st.success("Interview complete.")
        if st.button("Build initial PersonModel"):
            model = service.finalize_interview(participant_id)
            st.success(f"PersonModel v{model.version} created with {len(model.hypotheses)} hypotheses.")
            st.rerun()
    else:
        st.success("Interview complete and initial PersonModel built. See the Person Map tab.")

# -- 2. Person Map --------------------------------------------------------

with tabs[1]:
    st.subheader("Person Map")
    st.caption("These are model estimates, not psychological test scores.")
    rows = service.get_person_map(participant_id)
    if not rows:
        st.info("Complete the interview and build the initial PersonModel first.")
    else:
        for r in rows:
            header = f"{r['key']} — confidence {r['confidence']:.2f} ({r['confidence_level'].upper()})"
            with st.expander(header):
                st.write(r["value"])
                st.caption(r["confidence_label"])
                st.write(f"Status: {r['status']}")
                st.write(f"Observed in: {', '.join(r['contexts_observed']) or '(none)'}")
                st.write(f"Untested in: {', '.join(r['contexts_untested']) or '(none)'}")
                st.write(
                    f"Supporting evidence: {r['n_supporting']} · Contradicting: {r['n_contradicting']}"
                )
                st.caption(r["provenance"])

# -- 3. Calibration Lab -----------------------------------------------------

with tabs[2]:
    st.subheader("Calibration Lab")
    if service.get_person_model(participant_id) is None:
        st.info("Build the initial PersonModel (Interview tab) first.")
    else:
        round_key = f"round_{participant_id}"
        result_key = f"result_{participant_id}"

        if round_key not in st.session_state:
            if st.button("Start next calibration round"):
                scenario = service.next_scenario(participant_id, split=SplitType.CALIBRATION, active=True)
                if scenario is None:
                    st.warning("No more calibration scenarios available.")
                else:
                    st.session_state[round_key] = service.start_round(participant_id, scenario)
                    st.rerun()
        else:
            round_ = st.session_state[round_key]
            if result_key not in st.session_state:
                st.info("The Twin has already made its (hidden) prediction. Answer for real below.")
                predicted = render_human_answer_form(round_.scenario, key_prefix="calib")
                if predicted:
                    st.session_state[result_key] = service.record_calibration_response(
                        participant_id, round_, predicted
                    )
                    st.rerun()
            else:
                result = st.session_state[result_key]
                comparison = result.comparison

                st.markdown("### Human vs. Digital Twin")
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**HUMAN**")
                    st.write(comparison.human_response.action_choice)
                    st.caption(comparison.human_response.reasoning_summary)
                with col2:
                    st.markdown("**DIGITAL TWIN** (frozen before your answer)")
                    st.write(comparison.twin_response.action_choice)
                    st.caption(comparison.twin_response.reasoning_summary)

                st.markdown("### Fidelity (lower = more disagreement)")
                comp_df = pd.DataFrame.from_dict(
                    comparison.fidelity.components(), orient="index", columns=["loss"]
                )
                st.bar_chart(comp_df)
                st.metric("Overall fidelity", f"{comparison.fidelity.total_fidelity:.2f}")

                st.markdown("### Proposed PersonModel updates")
                if not comparison.proposals:
                    st.info("No updates proposed for this round.")
                for i, proposal in enumerate(comparison.proposals):
                    decision_key = f"decision_{participant_id}_{round_.scenario.id}_{i}"
                    st.markdown(f"**{proposal.key}**")
                    st.write(f"Existing: {proposal.previous_value}")
                    st.write(
                        f"Proposed: {proposal.proposed_value} "
                        f"(confidence {proposal.proposed_confidence:.2f})"
                    )
                    st.caption(proposal.rationale)
                    if decision_key in st.session_state:
                        st.caption(f"Reviewed: {st.session_state[decision_key]}")
                        continue
                    c1, c2, c3, c4 = st.columns([1, 1, 2, 1])
                    if c1.button("Accept", key=f"accept_{decision_key}"):
                        service.apply_decision(
                            participant_id, round_.scenario, proposal, ReviewDecision.ACCEPT, result.evidence_id
                        )
                        st.session_state[decision_key] = "accepted"
                        st.rerun()
                    if c2.button("Reject", key=f"reject_{decision_key}"):
                        service.apply_decision(
                            participant_id, round_.scenario, proposal, ReviewDecision.REJECT, result.evidence_id
                        )
                        st.session_state[decision_key] = "rejected"
                        st.rerun()
                    edited_value = c3.text_input("Edit instead", key=f"edit_{decision_key}")
                    if c4.button("Submit edit", key=f"submitedit_{decision_key}") and edited_value:
                        service.apply_decision(
                            participant_id,
                            round_.scenario,
                            proposal,
                            ReviewDecision.EDIT,
                            result.evidence_id,
                            edited_value=edited_value,
                        )
                        st.session_state[decision_key] = f"edited: {edited_value}"
                        st.rerun()

                st.divider()
                if st.button("Start next round"):
                    del st.session_state[round_key]
                    del st.session_state[result_key]
                    st.rerun()

# -- 4. Blind Evaluation ------------------------------------------------

with tabs[3]:
    st.subheader("Blind Evaluation")
    st.caption(
        "Held-out scenarios: scored against the frozen Twin prediction, "
        "but never turned into evidence or hypothesis updates."
    )
    if service.get_person_model(participant_id) is None:
        st.info("Build the initial PersonModel first.")
    else:
        held_out_splits = [SplitType.VALIDATION, SplitType.HIDDEN_TEST, SplitType.OUT_OF_DOMAIN_TEST]
        split_choice = st.selectbox("Split", options=held_out_splits, format_func=lambda s: s.value)

        eval_round_key = f"eval_round_{participant_id}"
        if eval_round_key not in st.session_state:
            if st.button("Start held-out round"):
                scenario = service.next_scenario(participant_id, split=split_choice, active=False)
                if scenario is None:
                    st.warning("No more scenarios in this split.")
                else:
                    st.session_state[eval_round_key] = service.start_round(participant_id, scenario)
                    st.rerun()
        else:
            round_ = st.session_state[eval_round_key]
            predicted = render_human_answer_form(round_.scenario, key_prefix="heldout")
            if predicted:
                fidelity = service.record_held_out_response(participant_id, round_, predicted)
                st.metric("Held-out fidelity", f"{fidelity.total_fidelity:.2f}")
                st.json(fidelity.components())
                del st.session_state[eval_round_key]

        st.markdown("### Resolution curve")
        st.caption(
            "x = number of calibration observations so far · "
            "y = fidelity on held-out (validation / hidden_test / out_of_domain_test) scenarios"
        )
        curve = service.resolution_curve(participant_id)
        if curve.empty:
            st.info("No held-out evaluations yet.")
        else:
            st.line_chart(curve.set_index("calibration_observation_count")["total_fidelity"])
            st.dataframe(curve)

# -- 5. Research Dashboard -----------------------------------------------

with tabs[4]:
    st.subheader("Research Dashboard")
    dash = service.research_dashboard(participant_id)
    col1, col2, col3 = st.columns(3)
    col1.metric("Total observations", dash["total_observations"])
    col2.metric("Corrections", dash["n_corrections"])
    col3.metric("Contradictions flagged", dash["contradiction_count"])
    if dash["held_out_fidelity_mean"] is not None:
        st.metric("Mean held-out fidelity", f"{dash['held_out_fidelity_mean']:.2f}")
    else:
        st.info("SIMULATION UNCERTAINTY HIGH — no held-out evaluations recorded yet.")
    st.write("Observations by source:", dash["observations_by_source"])
    st.write("Hypothesis confidence breakdown:", dash["hypotheses"])
    st.write("Scenario coverage by responder type:", dash["scenario_coverage"])

# -- 6. Data & Privacy -------------------------------------------------

with tabs[5]:
    st.subheader("Data & Privacy")
    st.caption("Local-first SQLite storage (spec section 34). No hidden telemetry.")

    export_data = service.export_data(participant_id)
    st.download_button(
        "Export this participant's data (JSON)",
        data=json.dumps(export_data, indent=2, default=str),
        file_name=f"{participant_id}_export.json",
        mime="application/json",
    )

    st.divider()
    st.warning("Delete all data for this participant. This cannot be undone.")
    confirm = st.text_input("Type the participant label to confirm deletion")
    if st.button("Delete all data") and confirm == participant.label:
        service.delete_all_data(participant_id)
        del st.session_state["participant_id"]
        st.rerun()
