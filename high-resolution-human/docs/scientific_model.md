# Scientific model

## Central question

Can we progressively learn a high-resolution generative model of an
individual from their responses to carefully selected scenarios, test
whether that model predicts their behavior and reasoning in genuinely
unseen situations, and then use two independently calibrated person-models
to simulate interaction dynamics across many possible future environments?

Milestone 1 (this codebase) addresses the first half of that question: the
single-person calibration loop and its held-out evaluation. DyadSim
(Milestone 2) is out of scope here.

## Valence, resolution, salience

Three variables the project keeps conceptually distinct:

- **Valence** — how positively or negatively a person feels about another.
- **Resolution** — how detailed the internal computational model is; not a
  fact count, but the presence of *conditional, generative rules* capable of
  explaining behavior across contexts (e.g. "autonomy_preference is high,
  but yields under high fairness stakes" rather than a flat trait label).
- **Salience** — how much attention the system allocates to refining a
  model of that person.

Milestone 1 only implements resolution (as calibrated confidence over a
fixed set of dimensions, `app/constants.py:CORE_DIMENSIONS`). Valence and
salience are DyadSim/future-milestone concerns.

## PersonModel

`app.models.person.PersonModel` holds `LatentHypothesis` entries, never
treated as known facts. Each hypothesis carries `confidence`,
`supporting_evidence`, `contradicting_evidence`, `contexts_observed`,
`contexts_untested`, `provenance`, and `timestamp` — see spec section 3.

Milestone 1 works with six core dimensions (`app/constants.py`) rather than
an open-ended vocabulary: `autonomy_preference`, `fairness_sensitivity`,
`conflict_directness`, `uncertainty_tolerance`, `novelty_preference`,
`risk_tolerance`. This keeps the deterministic MockLLM tractable and keeps
the resolution curve interpretable. A real LLM provider is not bound by this
fixed vocabulary and can discover open-ended conditional rules beyond it —
see docs/architecture.md, "Beyond the core dimensions."

### observation → interpretation → hypothesis

`app.models.evidence.Evidence` stores raw observations. `LatentHypothesis`
stores the interpretation/hypothesis layer, with explicit provenance back to
the evidence that produced or revised it. Participant corrections
(`app.models.evidence.Correction`) are stored as first-class, high-value
evidence, separate from the original response (spec section 9).

## Calibration loop

Implemented in `app.calibration.engine.CalibrationEngine`:

```
PersonModel -> uncertainty -> scenario selection -> Twin prediction (frozen)
  -> human response -> disagreement decomposition -> proposed update
  -> accept/edit/reject -> PersonModel(t+1)
```

The ordering guarantee — the Twin predicts before the human's real answer is
used — is enforced by the API shape, not just convention:
`CalibrationEngine.start_round` never receives a human response, and
`CalibrationEngine.compare` requires an already-frozen `CalibrationRound`.
`ParticipantService.start_round` persists the Twin's response immediately,
before any human answer exists, so it is genuinely frozen.

## Active learning

`app.calibration.active_learning.select_next_scenario` ranks candidate
scenarios by which dimension is least understood (untested, then LOW
confidence, then MEDIUM/HIGH), and picks a scenario tagged with that
dimension. This is scenario *selection* from a fixed, pre-authored bank
(`app.scenarios.library`), not the full discriminative-scenario *generator*
described in spec section 6 that would synthesize a novel scenario to split
two competing hypotheses from scratch — that generator is Milestone 3 scope.
`app.scenarios.generator.next_scenario_random` provides a matched,
deterministic random baseline for the RQ5 active-vs-random comparison.

## Historical vs. stated vs. hypothetical

Spec section 40 distinguishes stated principle, hypothetical behavior, and
historical behavior, and forbids assuming one is more truthful than another.
Milestone 1's response schema (`app.models.response.ResponseRecord`)
captures `action_choice` (what they'd do), `reasoning_summary` (why), and
free text — the schema does not collapse these, and the UI's "why" prompt
after every scenario (section 5's discriminating "why" vs "should"
questions) is asked for exactly this reason. Milestone 1 does not yet
implement a dedicated stated-vs-historical contradiction detector; that is a
natural extension once enough evidence accumulates per participant.

## Uncertainty (section 32)

`app.person_model.uncertainty.confidence_level` maps a hypothesis to
HIGH / MEDIUM / LOW. HIGH requires both a high raw confidence *and*
multi-domain evidence (≥3 domains) — a single-domain hypothesis is capped at
MEDIUM regardless of its raw confidence score, directly matching the spec's
own example ("observed several times but only in low-stakes contexts" →
MEDIUM, not HIGH).

## Methodological caution

Plausible role-play is not the same as faithful human simulation. This is
why held-out evaluation (docs/evaluation.md) is mandatory and structural,
not optional: `ParticipantService.record_held_out_response` scores a
response but never creates Evidence or UpdateProposals from it, so
validation / hidden_test / out_of_domain_test scenarios can never leak into
calibration.
