"""Fixtures shared between test files. The first day of the pipeline takes a minute (it includes
a backtest), so it is built once per test run and copied by the tests that change things."""

import shutil
from types import SimpleNamespace

import pytest

from airwatch.pipeline import run_daily
from airwatch.store import Store
from tests.fakes import StubLLM
from tests.pipeline_world import CFG, DAY, DAY1, clients, make_worlds


@pytest.fixture(scope="session")
def worlds():
    return make_worlds()


@pytest.fixture(scope="session")
def first_day(worlds, tmp_path_factory):
    root = tmp_path_factory.mktemp("project")
    store = Store(root)
    openaq, meteo = clients(worlds, DAY1)
    llm = StubLLM()
    result = run_daily(CFG, store, openaq, meteo, llm, DAY1)
    return SimpleNamespace(
        root=root, store=store, openaq=openaq, meteo=meteo, llm=llm, result=result
    )


@pytest.fixture
def project(first_day, worlds, tmp_path):
    """A private copy of the project after its first day, with fresh data providers."""
    shutil.copytree(first_day.root, tmp_path / "p")
    store = Store(tmp_path / "p")
    openaq, meteo = clients(worlds, DAY1 + DAY)
    return store, openaq, meteo
