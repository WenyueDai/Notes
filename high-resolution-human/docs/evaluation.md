# Evaluation

## Train / validation / test / out-of-domain separation (section 12)

`app.models.enums.SplitType` has four values: `calibration`, `validation`,
`hidden_test`, `out_of_domain_test`. `app.scenarios.library` tags every
value-collision scenario with exactly one split, and calibration/validation/
hidden_test scenarios are drawn from WORK / MONEY / FRIENDSHIP / DAILY while
out_of_domain_test scenarios are drawn from domains never used for
calibration (ROMANTIC_CONFLICT, CAREGIVING, RELOCATION, ETHICAL_DILEMMA,
LIFE_DESIGN) — see docs/scientific_model.md and spec section 13.

This separation is structural, not just a label: `ParticipantService`
exposes two different methods for recording a response —
`record_calibration_response` (scores AND proposes hypothesis updates) and
`record_held_out_response` (scores ONLY; never creates Evidence or an
UpdateProposal). A held-out scenario can never leak into the PersonModel
through the normal calibration path.

## Fidelity decomposition (sections 10-11)

`app.calibration.scorer.FidelityScorer` never reduces disagreement to text
similarity alone. Six components, each a loss in [0, 1]:

| Component | Method |
|---|---|
| action | exact match on `action_choice` (normalized) |
| emotion | 50% emotion-type match, 50% intensity distance |
| value | Jaccard distance over `values_activated` |
| reasoning | 1 − cosine similarity of `reasoning_summary` embeddings |
| strategy | exact match on `communication_strategy` |
| temporal | 1 − cosine similarity of `likely_followup_action` embeddings |

`FidelityResult.components()` always returns all six; nothing in the UI or
reports collapses them into a single number without also exposing the
breakdown — the same "landscape, not a score" principle DyadSim will apply
to compatibility applies here to predictive fidelity.

## Resolution curve (section 42)

`app.evaluation.fidelity.resolution_curve(session, participant_id)` returns
every held-out fidelity measurement (`split != "calibration"`), each tagged
with `calibration_observation_count` — the number of Evidence records
accumulated at the moment that measurement was taken. Plotting fidelity
against that count is the resolution curve; `ui/streamlit_app.py`'s Blind
Evaluation tab renders it live.

`tests/test_end_to_end.py::test_full_milestone_1_loop` is a minimal,
deterministic proof of RQ1/RQ4 groundwork: it deliberately leaves three
dimensions untested by the interview, measures held-out fidelity on one of
them before any calibration, runs active-learning calibration rounds, and
asserts fidelity on that exact same held-out scenario does not decrease —
and, since the true label becomes known, the Twin's next prediction on a
scenario targeting that dimension matches the human's answer exactly.

## Baselines (section 14)

`app.evaluation.baselines.run_baseline_comparison` scores five approaches
against the same held-out human answer, using the same `LLMProvider` and the
same `PredictedContent` schema so the comparison is apples-to-apples:

- **A — generic**: an empty PersonModel, no evidence.
- **B — demographic**: a short free-text life-context blurb, no structure.
- **C — questionnaire**: a short static trait-like summary, never updated.
- **D — biography**: the full interview transcript as static, unstructured
  context.
- **E — calibrated**: the real PersonModel + retrieved evidence (this
  project's actual contribution).

**Honest limitation under MockLLM**: because the mock cannot perform real
NLU, it only recognizes the specific `KNOWN TRAITS` / `TARGET DIMENSIONS`
prompt structure that Model E's prompt builder produces
(`app/llm/prompts/twin_prediction.py`). Baselines B/C/D inject free-form
text the mock cannot read, so under MockLLM, A/B/C/D collapse to
statistically the same "no usable signal" behavior, while only E improves.
That collapse is itself a real, reportable finding — it isolates the gain
from *structured, calibrated* evidence specifically, separate from context
volume — but it means the "B/C/D partially help, E helps most" pattern the
architecture is built to test can only be observed once a real
`LLMProvider` is plugged in (see docs/architecture.md). Do not read a strong
E > D under MockLLM as validating the model; read it as confirming the
plumbing is wired correctly.

## Circular evaluation (section 44)

`FidelityScorer` never asks the same model that produced a prediction to
also judge whether that prediction was correct. Action/value/strategy
fidelity are deterministic structured comparisons (exact match, Jaccard);
reasoning/temporal fidelity use embedding cosine similarity, which is a
fixed deterministic function, not an LLM judgment call. The only place an
LLM's own output feeds into anything resembling "was I right" is the
Calibration Engine's update *proposals* — and those are never auto-applied;
spec section 5 step 8's accept/edit/reject is enforced by
`ParticipantService.apply_decision`, which requires an explicit
`ReviewDecision` before any PersonModel version changes.

## What Milestone 1 does not evaluate

Cross-domain generalization curves broken out by domain
(`app.evaluation.fidelity.domain_resolution_curves` exists but isn't yet
surfaced with statistical testing), information-gain ranking beyond the
active-learning heuristic (RQ3), and any DyadSim-related metric are out of
scope — see spec sections 13, 43, and Milestones 2-3.
