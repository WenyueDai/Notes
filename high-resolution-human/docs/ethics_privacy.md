# Ethics & privacy

## Non-goals (section 46)

This is not, and must not become: MBTI-style matchmaking, astrology-style
matching, soulmate percentages, psychological diagnosis, secret profiling,
surveillance, a manipulation tool, deterministic divorce/infidelity
prediction, or a tool claiming to reveal another person's hidden thoughts.
Milestone 1 has no relationship-simulation code at all (DyadSim is out of
scope), but the same posture governs every future extension.

## Consent (section 35)

`app.models.person.Participant.is_self_reported` (default `True`) exists so
that once a second-participant / DyadSim feature is added, a model built
from Person A's *description of* Person B (rather than Person B's own
calibration data) can be labeled "Person A's model of Person B," never
"Person B's Digital Twin." Milestone 1 only supports self-reported
participants — the field is carried now specifically so this distinction
does not require a schema migration later.

## Privacy (section 34)

- **Local-first storage**: a single SQLite file
  (`HRH_DB_PATH`, default `./data/hrh.db`). No external service, no hidden
  telemetry, no network calls — `MockLLMProvider` is entirely offline, and
  the app makes no other outbound requests.
- **Explicit delete-all-data**: `ParticipantService.delete_all_data` /
  `app.database.repository.delete_all_data` removes every row referencing a
  participant (person model versions, evidence, corrections, responses,
  fidelity results, decisions, and the participant record itself), exposed
  in the UI's Data & Privacy tab with a type-to-confirm safeguard.
- **Personal-data export/import**: `ParticipantService.export_data` /
  `import_data` round-trip a participant's full history as JSON, also
  exposed in the UI.
- **Participant isolation**: every query in `app/database/repository.py` is
  scoped by `participant_id`; there is no cross-participant query path.
- **Never scrape**: nothing in this codebase reads private messages, email,
  social media, or workplace communications. All data comes from what the
  participant deliberately enters through the interview/calibration forms.

## What Milestone 1 does not yet provide

Encryption-at-rest is not implemented (the architecture is
"encryption-ready" in the sense that all persistence goes through one
repository module, so adding it is localized, but it isn't done). There is
no authentication layer — this is a single-user local research prototype,
not a hosted multi-tenant service.
