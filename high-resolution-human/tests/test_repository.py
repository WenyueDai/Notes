from __future__ import annotations

from app.calibration.scorer import FidelityResult
from app.database import repository as repo
from app.models.enums import EvidenceSource, ResponderType, SplitType
from app.models.evidence import Evidence
from app.models.person import LatentHypothesis, Participant, PersonModel
from app.models.response import EmotionRating, ResponseRecord


def _fidelity_result(**overrides) -> FidelityResult:
    defaults = dict(
        action_loss=0.0,
        emotion_loss=0.1,
        value_loss=0.0,
        reasoning_loss=0.2,
        strategy_loss=0.0,
        temporal_loss=0.1,
        weights={"action": 0.25, "emotion": 0.15, "value": 0.2, "reasoning": 0.2, "strategy": 0.1, "temporal": 0.1},
        total_loss=0.09,
        total_fidelity=0.91,
    )
    defaults.update(overrides)
    return FidelityResult(**defaults)


def test_participant_round_trip(db_session):
    p = Participant(label="Participant 001", life_context="works remotely")
    repo.create_participant(db_session, p)

    fetched = repo.get_participant(db_session, p.id)
    assert fetched == p
    assert [x.id for x in repo.list_participants(db_session)] == [p.id]


def test_person_model_versions_are_append_only(db_session):
    participant_id = "p1"
    v0 = PersonModel(participant_id=participant_id, version=0)
    v0.hypotheses["autonomy_preference"] = LatentHypothesis(
        key="autonomy_preference", value="high x", confidence=0.5
    )
    repo.save_person_model_version(db_session, v0)

    v1 = v0.with_hypothesis(
        LatentHypothesis(key="autonomy_preference", value="high x", confidence=0.7)
    )
    repo.save_person_model_version(db_session, v1)

    versions = repo.list_person_model_versions(db_session, participant_id)
    assert [m.version for m in versions] == [0, 1]

    latest = repo.get_latest_person_model(db_session, participant_id)
    assert latest.version == 1
    assert latest.hypotheses["autonomy_preference"].confidence == 0.7


def test_upsert_scenario_is_idempotent(db_session):
    from app.models.enums import Domain
    from app.models.scenario import Scenario

    s = Scenario(id="fixed_id", prompt="p1", domain=Domain.WORK, split=SplitType.CALIBRATION)
    repo.upsert_scenario(db_session, s)
    repo.upsert_scenario(db_session, s.model_copy(update={"prompt": "p2"}))

    all_scenarios = repo.list_scenarios(db_session)
    matching = [x for x in all_scenarios if x.id == "fixed_id"]
    assert len(matching) == 1
    assert matching[0].prompt == "p2"


def test_evidence_and_relevance_filter(db_session):
    participant_id = "p1"
    relevant = Evidence(
        participant_id=participant_id,
        source=EvidenceSource.CALIBRATION_RESPONSE,
        content="touches autonomy",
        related_hypotheses=["autonomy_preference"],
    )
    irrelevant = Evidence(
        participant_id=participant_id,
        source=EvidenceSource.CALIBRATION_RESPONSE,
        content="touches nothing tracked",
        related_hypotheses=["risk_tolerance"],
    )
    repo.add_evidence(db_session, relevant)
    repo.add_evidence(db_session, irrelevant)

    from app.models.enums import Domain
    from app.models.scenario import Scenario

    scenario = Scenario(
        id="s1", prompt="x", domain=Domain.WORK, split=SplitType.CALIBRATION,
        targets_hypotheses=["autonomy_preference"],
    )
    relevant_evidence = repo.list_relevant_evidence(db_session, participant_id, scenario, limit=10)
    assert relevant.id in {e.id for e in relevant_evidence}


def test_response_round_trip(db_session):
    response = ResponseRecord(
        scenario_id="s1",
        participant_id="p1",
        responder_type=ResponderType.HUMAN,
        action_choice="does the thing",
        emotions=[EmotionRating(type="calm", intensity=0.4)],
    )
    repo.save_response(db_session, response)
    fetched = repo.list_responses(db_session, "p1")
    assert len(fetched) == 1
    assert fetched[0].action_choice == "does the thing"
    assert fetched[0].emotions[0].type == "calm"


def test_fidelity_results_and_delete_all(db_session):
    participant_id = "p1"
    repo.create_participant(db_session, Participant(id=participant_id, label="P"))
    repo.save_fidelity_result(
        db_session,
        participant_id=participant_id,
        scenario_id="s1",
        twin_response_id="t1",
        human_response_id="h1",
        fidelity=_fidelity_result(),
        calibration_observation_count=3,
        split=SplitType.CALIBRATION,
    )
    rows = repo.list_fidelity_results(db_session, participant_id)
    assert len(rows) == 1
    assert rows[0]["calibration_observation_count"] == 3

    repo.delete_all_data(db_session, participant_id)
    assert repo.get_participant(db_session, participant_id) is None
    assert repo.list_fidelity_results(db_session, participant_id) == []


def test_export_import_round_trip(db_session):
    participant_id = "p1"
    repo.create_participant(db_session, Participant(id=participant_id, label="P"))
    repo.add_evidence(
        db_session,
        Evidence(participant_id=participant_id, source=EvidenceSource.INTERVIEW, content="hi"),
    )
    data = repo.export_participant_data(db_session, participant_id)

    repo.delete_all_data(db_session, participant_id)
    assert repo.get_participant(db_session, participant_id) is None

    repo.import_participant_data(db_session, data)
    assert repo.get_participant(db_session, participant_id) is not None
    assert len(repo.list_evidence(db_session, participant_id)) == 1
