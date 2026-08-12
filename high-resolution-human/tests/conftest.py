from __future__ import annotations

import pytest

from app.database.db import init_db, make_engine, make_session_factory
from app.llm.mock_provider import MockLLMProvider
from app.services.participant_service import ParticipantService, seed_scenarios


@pytest.fixture
def llm() -> MockLLMProvider:
    return MockLLMProvider()


@pytest.fixture
def session_factory():
    engine = make_engine(":memory:")
    init_db(engine)
    factory = make_session_factory(engine)
    seed_scenarios(factory)
    return factory


@pytest.fixture
def db_session(session_factory):
    with session_factory() as session:
        yield session


@pytest.fixture
def service(tmp_path, llm) -> ParticipantService:
    return ParticipantService(llm=llm, db_path=str(tmp_path / "test.db"))
