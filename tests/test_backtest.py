import json

import numpy as np
import pandas as pd
import pytest

from airwatch import backtest as bt
from airwatch import features as f
from airwatch import models
from tests.helpers import make_config
from tests.synthetic import generate

FAST = {
    "model": {"max_iter": 60},
    "backtest": {"min_train_days": 300, "refit_every_days": 60, "bootstrap_samples": 200},
}


def table_for(world, lead=0):
    return f.build_table(
        world.daily, world.hourly_pm["pm25"], world.wx_daily(f.vintage_for_lead(lead)), lead, []
    )


@pytest.fixture(scope="module")
def run():
    cfg = make_config(**FAST)
    world = generate(seed=11)
    table = table_for(world)
    return cfg, table, bt.run_backtest(table, cfg)


@pytest.mark.leakage
def test_training_rows_are_only_those_whose_outcome_was_known_on_the_first_morning():
    world = generate(seed=2)
    table = table_for(world, lead=2)
    first_issue = pd.Timestamp("2025-06-01")
    rows = bt.training_rows(table, first_issue)
    assert rows["target_date"].max() == first_issue - pd.Timedelta(days=1)
    assert not (rows["target_date"] >= first_issue).any()
    assert rows.index.max() == first_issue - pd.Timedelta(days=3)  # lead 2: issued two days earlier


@pytest.mark.leakage
def test_no_model_is_ever_trained_on_an_outcome_it_is_asked_to_predict(monkeypatch):
    cfg = make_config(**FAST)
    seen = []
    original = models.QuantileForecaster.fit

    def spy(self, table):
        seen.append(table["target_date"].max())
        return original(self, table)

    monkeypatch.setattr(models.QuantileForecaster, "fit", spy)
    out = bt.run_backtest(table_for(generate(seed=4), lead=1), cfg)
    folds = sorted(out["fold"].unique())
    assert len(folds) >= 3 and len(seen) == 2 * len(folds)  # two boosted models per fold
    for fold, latest_training_target in zip(folds, seen[0::2], strict=True):
        assert latest_training_target < pd.Timestamp(fold)
        first_test_issue = out.loc[out["fold"] == fold, "issue_date"].min()
        assert latest_training_target < first_test_issue


def test_the_predictions_table_is_complete_and_ordered(run):
    cfg, table, out = run
    assert list(out.columns) == bt.PREDICTION_COLUMNS
    assert out["issue_date"].is_monotonic_increasing and out["issue_date"].is_unique
    assert (
        out["y"].notna().all() and out["gbm_p50"].notna().all() and out["persistence"].notna().all()
    )
    assert (out["gbm_p10"] <= out["gbm_p50"]).all() and (out["gbm_p50"] <= out["gbm_p90"]).all()
    assert (out["gbm_cal_low"] <= out["gbm_p50"]).all() and (
        out["gbm_p50"] <= out["gbm_cal_high"]
    ).all()
    first = table.loc[table["y"].notna(), "target_date"].min() + pd.Timedelta(
        days=cfg.backtest.min_train_days
    )
    assert out["issue_date"].min() >= first


def test_where_wind_and_rain_matter_the_model_beats_persistence_and_uses_the_weather(run):
    cfg, _, out = run
    result = bt.summarise(out, cfg)
    assert result["skill_vs_persistence"]["gbm"]["value"] > 0.1
    assert result["skill_vs_persistence"]["gbm"]["ci_low"] > 0  # not just luck
    assert result["models"]["gbm"]["mae"] < result["models"]["climatology"]["mae"]
    assert result["weather_gain"]["mae_reduction"] > 0 and result["weather_gain"]["ci_low"] > 0
    json.dumps(__import__("airwatch.metrics", fromlist=["jsonable"]).jsonable(result))


def test_calibrated_ranges_are_closer_to_the_stated_level_than_raw_ones(run):
    cfg, _, out = run
    interval = bt.summarise(out, cfg)["interval"]
    assert abs(interval["coverage_calibrated"] - 0.8) <= abs(interval["coverage_raw"] - 0.8) + 0.02
    assert 0.7 <= interval["coverage_calibrated"] <= 0.9


def test_where_nothing_can_be_predicted_the_model_does_not_pretend_to():
    """In a world of pure noise, no model may look clearly better than the long-run median."""
    cfg = make_config(**FAST)
    world = generate(seed=21, kind="noise")
    out = bt.run_backtest(table_for(world), cfg)
    result = bt.summarise(out, cfg)
    assert result["models"]["gbm"]["mae"] > 0.93 * result["models"]["climatology"]["mae"]
    assert (
        result["weather_gain"]["ci_low"] < 0.01 * result["models"]["gbm"]["mae"]
        or result["weather_gain"]["ci_high"] > 0
    )
    assert result["weather_gain"]["mae_reduction"] < 0.05 * result["models"]["gbm"]["mae"]


def test_too_little_history_gives_an_empty_result_not_a_crash():
    cfg = make_config(**FAST)
    short = generate(start="2024-01-01", end="2024-06-30", seed=1)
    out = bt.run_backtest(table_for(short), cfg)
    assert out.empty and list(out.columns) == bt.PREDICTION_COLUMNS
    assert np.isnan(table_for(short)["y"]).sum() >= 0
