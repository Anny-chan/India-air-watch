"""A small made-up world with fake data providers, shared by the pipeline and dashboard tests."""

import pandas as pd

from tests.fakes import FakeMeteo, FakeOpenAQ
from tests.helpers import make_config
from tests.synthetic import generate

CFG = make_config(
    history_start="2024-10-01",
    model={"max_iter": 30, "min_train_rows": 150},
    backtest={"min_train_days": 200, "refit_every_days": 60, "bootstrap_samples": 100},
)
DAY1 = pd.Timestamp("2026-03-10 09:15")
HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)


def make_worlds():
    return {
        city.id: generate("2024-10-01", "2026-05-31", seed=i, diwali=("2024-10-31", "2025-10-20"))
        for i, city in enumerate(CFG.cities)
    }


def clients(worlds, now):
    return FakeOpenAQ(worlds, now), FakeMeteo(worlds, CFG.cities, now)


def advance(openaq, meteo, now):
    openaq.until = now.floor("h")
    meteo.now = now
