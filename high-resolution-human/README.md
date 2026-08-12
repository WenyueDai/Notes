# High-Resolution Human / DyadSim

## What it is

An experimental research framework for individualized behavioral-model
calibration. Given a participant's answers to carefully selected scenarios,
it builds a structured, uncertain latent model of that person (a
"PersonModel"), predicts their response to scenarios it hasn't seen yet
*before* being shown the real answer, compares prediction to reality, and
iteratively refines the model — with every step inspectable and every
confidence level shown explicitly.

**This repository currently implements Milestone 1**: the single-person
calibration vertical slice (spec sections 38 / 48). DyadSim, the two-person
interaction simulator, is designed for in the top-level project prompt but
not yet built here — see "Roadmap" below.

## What it is not

A validated predictor of relationships, compatibility, or human destiny. Not
a personality test, not a fortune-telling app, not a diagnosis tool. See
`docs/ethics_privacy.md`, "Non-goals," for the explicit list.

Prediction on data the model has already seen proves nothing. Every claim
this system makes about predictive fidelity is qualified by *which split*
that measurement came from (`docs/evaluation.md`) — held-out fidelity is the
only fidelity that means anything.

## Core loop

```
observation -> latent hypothesis -> prediction -> human calibration
    -> uncertainty reduction -> held-out evaluation
```

Concretely: an interview builds an initial low-resolution PersonModel; each
calibration round has the Twin predict a scenario response *before* seeing
the participant's real answer (frozen prediction, spec section 5); the
disagreement is decomposed into six named components
(`docs/evaluation.md`), and the participant accepts, edits, or rejects every
proposed PersonModel update. Held-out scenarios (validation / hidden_test /
out_of_domain_test) are scored but structurally never used to update the
model, so the resolution curve — fidelity vs. number of calibration
observations — measures genuine generalization, not memorization.

## Quickstart

```bash
cd high-resolution-human
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# run the test suite
pytest

# run a full offline demo of the calibration loop (no API key needed)
python scripts/run_demo.py

# launch the interactive UI
streamlit run ui/streamlit_app.py
```

No API key is required: Milestone 1 ships with `MockLLMProvider`, a fully
deterministic, offline stand-in for a real LLM (see
`app/llm/mock_provider.py` and `docs/architecture.md` for exactly what it
can and can't do). Swapping in a real provider later means adding one new
`LLMProvider` subclass — nothing else in the codebase needs to change.

## Evaluation

`docs/evaluation.md` covers this in full; summary:

- **Splits**: calibration / validation / hidden_test / out_of_domain_test,
  structurally separated — held-out responses can never feed back into the
  PersonModel.
- **Baselines**: the calibrated model (E) is compared against a
  no-information baseline (A), a demographic blurb (B), a static
  questionnaire-style summary (C), and a static biography (D) — the
  architecture never assumes E wins; it measures.
- **Fidelity**: six named components (action, emotion, value, reasoning,
  strategy, temporal), never collapsed to one number without also showing
  the breakdown.
- **Resolution curve**: held-out fidelity plotted against the number of
  calibration observations — the central Milestone-1 output.

## Privacy

Local-first SQLite storage, no hidden telemetry, explicit delete-all-data
and export/import controls, strict participant isolation. See
`docs/ethics_privacy.md`. Consent labeling ("Person A's model of Person B"
vs. a genuine Digital Twin) is designed into the `Participant` schema now,
ahead of the second-participant / DyadSim work that will need it.

## Research grounding

The project's premises, laid out in full in `docs/scientific_model.md`, draw
on:

- **Individualized generative agents**: rich interview/self-report data can
  ground LLM-based agents that reproduce some individual-level behavioral
  responses better than demographic descriptions alone — motivating the
  interview stage and the baseline comparisons in `app/evaluation/`.
- **Personalized reasoning agents**: predicting a specific individual is
  harder than predicting population averages; behavioral similarity should
  be evaluated on held-out situations; active questioning can reduce
  uncertainty about latent reasoning structure — motivating the
  train/validation/hidden_test/out_of_domain split and the active-learning
  scenario selector.
- **Multi-agent relationship simulation**: separately grounded agents
  interacting within shared, explicit environments — the conceptual basis
  for the not-yet-built DyadSim milestone.
- **Methodological caution**: plausible role-play is not the same as
  faithful human simulation — the reason held-out evaluation is structural
  rather than optional throughout this codebase.

## Roadmap

- **Milestone 1 (this repo)**: single-person calibration loop. Done.
- **Milestone 2**: DyadSim — two independently calibrated agents, a
  SceneMaster, explicit RelationshipState, multi-turn interaction, stochastic
  replicates, three stress domains (relocation, unequal career outcomes,
  conflict-and-repair).
- **Milestone 3**: active learning proper — a discriminative-scenario
  *generator* that synthesizes a novel scenario to split two competing
  hypotheses, rather than Milestone 1's *selection* from a fixed bank.

## Repository layout

```
high-resolution-human/
├── app/
│   ├── models/          Pydantic domain models (Participant, PersonModel, Evidence, Scenario, ResponseRecord)
│   ├── llm/              LLMProvider abstraction, MockLLMProvider, prompt builders
│   ├── person_model/     builder / predictor / updater / uncertainty
│   ├── calibration/       FidelityScorer, CalibrationEngine, active learning
│   ├── scenarios/         interview + value-collision scenario bank
│   ├── evaluation/        baselines, fidelity aggregation, research dashboard
│   ├── database/          SQLAlchemy ORM + repository (SQLite, local-first)
│   └── services/          ParticipantService facade
├── ui/streamlit_app.py    interactive MVP (steps 1-6)
├── scripts/run_demo.py    offline end-to-end smoke test / demo
├── tests/                 pytest suite (unit + integration), deterministic
└── docs/                  scientific_model, architecture, evaluation, ethics_privacy
```
