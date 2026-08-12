# Architecture (Milestone 1)

## Layers implemented

| Spec layer | Module | Notes |
|---|---|---|
| 1. Base model | `app/llm/base.py`, `app/llm/mock_provider.py` | `LLMProvider` ABC; `MockLLMProvider` is the only concrete provider in M1 |
| 2. Structured PersonModel | `app/models/person.py` | Pydantic, versioned, append-only at the storage layer |
| 3. Evidence Store | `app/models/evidence.py`, `app/database/repository.py` | SQLite via SQLAlchemy |
| 4. Retrieval | `app/database/repository.py:list_relevant_evidence` | Simple hypothesis/domain filter, not a vector index — adequate at this data scale |
| 5. Twin Agent | `app/person_model/predictor.py` | `predict_twin_response` |
| 6. Calibration Engine | `app/calibration/engine.py`, `app/person_model/updater.py` | `CalibrationEngine`, disagreement decomposition |
| 7. Active Scenario Generator | `app/calibration/active_learning.py`, `app/scenarios/generator.py` | *Selection* from a fixed bank (Milestone 1); full *generation* of novel discriminative scenarios is Milestone 3 |
| 8. DyadSim | — | Out of scope for Milestone 1 |

`app/services/participant_service.py` is the facade every caller (UI, tests,
demo script) goes through. It owns session lifecycle and enforces the rule
that calibration-split rounds feed evidence back into the model while
validation/hidden_test/out_of_domain_test rounds never do.

## Why no FastAPI / Alembic in Milestone 1

The spec's suggested repository structure lists no `api/` package, and
Streamlit is explicitly the recommended MVP frontend. `ui/streamlit_app.py`
calls `ParticipantService` directly — there is no HTTP boundary to justify
yet at single-process, single-user scale. An HTTP API layer (FastAPI) is
natural once DyadSim needs to run agents concurrently or the system needs a
non-Streamlit client; nothing in the module layout below would need to
change to add it.

SQLite tables are created with `Base.metadata.create_all` on every startup
(`app/database/db.py:init_db`), which is safe for a fixed, append-only-ish
schema that hasn't shipped a breaking change yet. Alembic migrations become
worth the overhead once the schema needs to evolve under real user data.

## The core dimensions and the deterministic mock

Milestone 1 fixes a small vocabulary of six dimensions
(`app/constants.py:CORE_DIMENSIONS`) rather than an open-ended trait space.
This is what makes `MockLLMProvider` (`app/llm/mock_provider.py`) tractable:
it doesn't perform real natural-language understanding. It:

- derives a deterministic "hidden ground truth" trait vector per
  participant (`hidden_value`, used only by `ground_truth_response` and
  tests — never by code standing in for the modeling system itself, or the
  loop would be trivially self-fulfilling);
- parses small machine-readable markers (`dimension=high` / `low`) out of
  interview transcripts and response text to synthesize hypotheses and
  proposed updates;
- embeds text with a feature-hashing bag-of-tokens vector (a real, if crude,
  embedding technique) for reasoning/temporal fidelity scoring.

**This is a plumbing/testing mock, not a language model.** A real human
typing free text into the Streamlit UI will not produce those markers, so
with MockLLM selected, hypothesis updates from genuine free-form answers
default to low-confidence/no-op. The Calibration Lab UI works around this by
also asking the participant to directly self-tag which of the scenario's
targeted dimension(s) their answer reflects (a `high`/`low` radio button
next to the free-text box) — a structured, honest data-collection method
that requires no NLU from the model, and that a real LLMProvider would
simply read like any other reasoning text if that radio button is removed.

Swapping in a real `LLMProvider` (Anthropic, OpenAI, etc.) removes this
limitation without touching `person_model/`, `calibration/`, `evaluation/`,
or the database layer — only a new subclass of `LLMProvider` is needed.

## Beyond the core dimensions

A real LLM provider is not restricted to `CORE_DIMENSIONS`. The
`InitialPersonModelDraft` / `UpdateProposalDraft` schemas
(`app/person_model/schemas.py`) accept an arbitrary `key`; the prompt
templates in `app/llm/prompts/` name the six dimensions as a starting
checklist ("DIMENSIONS TO ASSESS"), not a hard constraint. Extending the
active-learning ranking and Person Map UI to a fully open-ended hypothesis
set is straightforward future work once a real provider makes it useful.

## Data model notes

- All timestamps are naive-but-UTC `datetime` objects (see the `_now()`
  helpers in `app/models/*.py`), not timezone-aware. SQLite's default
  SQLAlchemy `DateTime` type round-trips tz-aware datetimes incorrectly
  (the `+00:00` suffix isn't parsed back), so the whole app standardizes on
  naive UTC rather than working around that per call site.
- Nested Pydantic structures (hypotheses, emotions, evidence lists) are
  stored as JSON columns via `model_dump(mode="json")`, keeping SQLAlchemy
  and ORM code (`app/database/orm.py`) entirely decoupled from the
  Pydantic domain models it stores — `app/database/repository.py` is the
  only translation layer.
- `PersonModel` versions are append-only: `save_person_model_version` always
  inserts a new row; nothing overwrites or deletes a prior version except
  the explicit "delete all data for this participant" privacy control.
