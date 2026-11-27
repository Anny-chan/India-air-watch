import numpy as np
import pandas as pd
import pytest

from airwatch import features as f
from airwatch.models import Climatology, QuantileForecaster, RidgeForecaster, quantile_names
from tests.helpers import make_config
from tests.synthetic import generate

CFG = make_config(model={"max_iter": 80})


@pytest.fixture(scope="module")
def table():
    world = generate(seed=5)
    full = f.build_table(world.daily, world.hourly_pm["pm25"], world.wx_daily(1), 0, [])
    return full[f.usable_rows(full, with_weather=True)]


def split(table):
    cut = pd.Timestamp("2026-01-01")
    return table[table["target_date"] < cut], table[table.index >= cut]


def test_quantile_names():
    assert quantile_names((0.1, 0.5, 0.9)) == ["p10", "p50", "p90"]


def test_quantile_forecasts_are_ordered_and_positive(table):
    train, test = split(table)
    out = QuantileForecaster(f.FEATURES_ALL, CFG.model).fit(train).predict(test)
    assert list(out.columns) == ["p10", "p50", "p90"]
    assert (out["p10"] <= out["p50"]).all() and (out["p50"] <= out["p90"]).all()
    assert (out >= 0).all().all()
    assert out.index.equals(test.index)


def test_the_range_covers_about_the_stated_share_of_outcomes(table):
    train, test = split(table)
    out = QuantileForecaster(f.FEATURES_ALL, CFG.model).fit(train).predict(test)
    inside = ((test["y"] >= out["p10"]) & (test["y"] <= out["p90"])).mean()
    assert 0.6 <= inside <= 0.95  # nominal 0.8; a loose bound, calibration is tested elsewhere


def test_the_model_uses_what_matters_in_this_made_up_world(table):
    train, test = split(table)
    model = QuantileForecaster(f.FEATURES_ALL, CFG.model).fit(train)
    with_weather = np.abs(test["y"] - model.predict(test)["p50"]).mean()
    scrambled = test.copy()
    for column in ("wind_mean", "wind_u", "wind_v", "precip_sum"):
        scrambled[column] = np.random.default_rng(0).permutation(scrambled[column].to_numpy())
    worse = np.abs(test["y"] - model.predict(scrambled)["p50"]).mean()
    assert worse > with_weather * 1.05  # destroying the wind and rain information hurts


def test_training_twice_gives_identical_forecasts(table):
    train, test = split(table)
    a = QuantileForecaster(f.FEATURES_ALL, CFG.model).fit(train).predict(test)
    b = QuantileForecaster(f.FEATURES_ALL, CFG.model).fit(train).predict(test)
    pd.testing.assert_frame_equal(a, b)


def test_missing_inputs_do_not_break_the_trees(table):
    train, test = split(table)
    model = QuantileForecaster(f.FEATURES_ALL, CFG.model).fit(train)
    holey = test.copy()
    holey[["wind_mean", "pm_lag1"]] = np.nan
    assert model.predict(holey)["p50"].notna().all()


def test_ridge_is_a_working_linear_baseline_even_with_gaps(table):
    train, test = split(table)
    train = train.copy()
    train.loc[train.index[:50], "pm_mean30"] = np.nan
    train["cloud_mean"] = np.nan  # a feature that is entirely missing
    prediction = RidgeForecaster(f.FEATURES_ALL).fit(train).predict(test)
    assert prediction.notna().all() and (prediction > 0).all()
    assert np.abs(test["y"] - prediction).mean() < test["y"].mean()


def test_climatology_is_the_median_of_the_same_time_of_year():
    dates = pd.date_range("2022-01-01", "2024-12-31", freq="D")
    winter = np.where((dates.month == 12) | (dates.month <= 2), 100.0, 20.0)
    clim = Climatology().fit(dates, winter)
    out = clim.predict(pd.DatetimeIndex(["2025-01-10", "2025-07-10", "2025-12-25"]))
    assert out.tolist() == [
        100.0,
        20.0,
        100.0,
    ]  # 25 December is near the new year: the circle wraps


def test_climatology_says_nothing_when_it_has_too_little_to_go_on():
    clim = Climatology(min_samples=10).fit(pd.date_range("2024-01-01", periods=5), np.ones(5))
    assert np.isnan(clim.predict(pd.DatetimeIndex(["2025-01-03"]))).all()
    assert np.isnan(Climatology().predict(pd.DatetimeIndex(["2025-01-03"]))).all()


def test_a_feature_without_any_values_is_ignored_instead_of_crashing(table):
    # scikit-learn 1.9 raises on an all-missing column; e.g. no Diwali in the training period.
    train, test = split(table)
    train, test = train.copy(), test.copy()
    train["diwali_offset"] = np.nan
    model = QuantileForecaster(f.FEATURES_ALL, CFG.model).fit(train)
    assert "diwali_offset" not in model.features_used
    assert model.predict(test)["p50"].notna().all()
