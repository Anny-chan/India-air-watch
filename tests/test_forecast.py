import json

import numpy as np
import pandas as pd
import pytest

from airwatch import forecast as fc
from airwatch import models, naqi, qc
from airwatch.dataset import CityData
from airwatch.ledger import FORECAST_COLUMNS
from tests.helpers import make_config
from tests.synthetic import generate

CFG = make_config(model={"max_iter": 40, "min_train_rows": 200})
ISSUE = pd.Timestamp("2026-03-10")
NOW = ISSUE + pd.Timedelta(hours=9, minutes=15)
DAY = pd.Timedelta(days=1)


def city_data(hourly: pd.DataFrame, cfg=CFG) -> CityData:
    daily = qc.daily_from_hourly(hourly, cfg.qc.min_hours_per_day)
    return CityData(cfg.city("kolkata"), hourly, daily, qc.QCCounts(), sensors=4)


@pytest.fixture(scope="module")
def world():
    return generate(seed=21)


@pytest.fixture(scope="module")
def weather(world):
    return {n: world.wx_daily(n) for n in (1, 2, 3)}


@pytest.fixture(scope="module")
def live(world):
    wx = world.wx_daily(1)
    return wx[wx.index >= ISSUE]


@pytest.fixture(scope="module")
def base(world, weather, live):
    return fc.forecast_city(CFG, city_data(world.hourly_pm), weather, ISSUE, NOW, live_weather=live)


# -- the shape of a forecast ----------------------------------------------------------------------


def test_a_forecast_has_one_complete_row_per_lead(base, world):
    rows = base.rows
    assert list(rows.columns) == FORECAST_COLUMNS
    assert list(rows["lead"]) == [0, 1, 2]
    assert list(rows["target_date"]) == [ISSUE, ISSUE + DAY, ISSUE + 2 * DAY]
    assert (rows["issue_date"] == ISSUE).all() and (rows["issued_at"] == NOW).all()
    assert (rows["city"] == "kolkata").all() and (rows["model"] == fc.MODEL_NAME).all()
    assert (
        rows["weather_used"].all() and not rows["calibrated"].any()
    )  # no calibration history given
    assert ((rows["p10_raw"] <= rows["p50"]) & (rows["p50"] <= rows["p90_raw"])).all()
    assert ((rows["p10"] <= rows["p50"]) & (rows["p50"] <= rows["p90"])).all()
    assert (rows["p10"] == rows["p10_raw"]).all() and (rows["p90"] == rows["p90_raw"]).all()
    assert list(rows["band"]) == [naqi.band_index(v) for v in rows["p50"]]
    assert base.notes == [] and set(base.n_train) == {0, 1, 2}


def test_the_baselines_are_recorded_next_to_the_forecast(base, world):
    rows = base.rows
    yesterday = world.daily.loc[ISSUE - DAY]
    assert rows["persistence"].to_numpy() == pytest.approx(yesterday)
    assert rows["climatology"].between(20, 400).all()
    assert rows["cams_raw"].isna().all() and rows["cams_corrected"].isna().all()  # none supplied


def test_the_inputs_of_each_forecast_are_stored_for_audit(base, world):
    first = json.loads(base.rows["features"].iloc[0])
    assert first["pm_lag1"] == pytest.approx(world.daily.loc[ISSUE - DAY], rel=1e-3)
    assert first["n_train"] == base.n_train[0]
    assert {"t2m_mean", "wind_mean", "doy_sin", "dow"} <= set(first)


# -- no peeking ------------------------------------------------------------------------------------


@pytest.mark.leakage
def test_nothing_from_the_issue_day_onward_can_change_a_forecast(world, weather, live, base):
    wrecked = world.hourly_pm.copy()
    wrecked.loc[wrecked.index >= ISSUE, "pm25"] *= 50.0
    wrecked_weather = {n: w.copy() for n, w in weather.items()}
    for w in wrecked_weather.values():
        w.loc[w.index >= ISSUE, :] = 999.0
    again = fc.forecast_city(
        CFG, city_data(wrecked), wrecked_weather, ISSUE, NOW, live_weather=live
    )
    pd.testing.assert_frame_equal(base.rows, again.rows)


@pytest.mark.leakage
def test_every_model_is_trained_only_on_outcomes_known_that_morning(
    world, weather, live, monkeypatch
):
    seen = []
    original = models.QuantileForecaster.fit

    def spy(self, table):
        seen.append(table["target_date"].max())
        return original(self, table)

    monkeypatch.setattr(models.QuantileForecaster, "fit", spy)
    fc.forecast_city(CFG, city_data(world.hourly_pm), weather, ISSUE, NOW, live_weather=live)
    assert len(seen) == 3 and all(latest < ISSUE for latest in seen)


def test_a_late_rerun_of_the_same_day_gives_the_same_forecast(world, weather, live, base):
    later = fc.forecast_city(
        CFG,
        city_data(world.hourly_pm),
        weather,
        ISSUE,
        NOW + pd.Timedelta(hours=10),
        live_weather=live,
    )
    assert (later.rows.drop(columns="issued_at").reset_index(drop=True)).equals(
        base.rows.drop(columns="issued_at").reset_index(drop=True)
    )


# -- missing inputs --------------------------------------------------------------------------------


def test_without_a_live_weather_forecast_the_model_runs_without_weather(world, weather):
    out = fc.forecast_city(CFG, city_data(world.hourly_pm), weather, ISSUE, NOW)
    assert list(out.rows["lead"]) == [0, 1, 2] and not out.rows["weather_used"].any()
    assert "t2m_mean" not in json.loads(out.rows["features"].iloc[0])
    assert sum("no live weather" in note for note in out.notes) == 3


def test_a_live_forecast_with_holes_counts_as_missing(world, weather, live):
    broken = live.copy()
    broken["wind_mean"] = np.nan
    out = fc.forecast_city(
        CFG, city_data(world.hourly_pm), weather, ISSUE, NOW, live_weather=broken
    )
    assert not out.rows["weather_used"].any()


def test_too_little_archived_weather_falls_back_to_the_model_without_it(world, weather, live):
    short = {n: w[w.index >= ISSUE - 100 * DAY] for n, w in weather.items()}
    out = fc.forecast_city(CFG, city_data(world.hourly_pm), short, ISSUE, NOW, live_weather=live)
    assert len(out.rows) == 3 and not out.rows["weather_used"].any()
    assert any("with archived weather" in note for note in out.notes)


def test_a_city_without_enough_history_gets_no_forecast_and_a_reason(world, weather, live):
    cfg = make_config(model={"max_iter": 40, "min_train_rows": 5000})
    out = fc.forecast_city(
        cfg, city_data(world.hourly_pm, cfg), weather, ISSUE, NOW, live_weather=live
    )
    assert out.rows.empty and list(out.rows.columns) == FORECAST_COLUMNS
    assert sum("training days" in note for note in out.notes) == 3


def test_data_that_is_too_old_is_not_forecast_from(world, weather, live):
    hourly = world.hourly_pm[
        world.hourly_pm.index < ISSUE - 3 * DAY
    ]  # newest complete day: ISSUE - 4
    out = fc.forecast_city(CFG, city_data(hourly), weather, ISSUE, NOW, live_weather=live)
    assert out.rows.empty and "no forecast is issued from data that old" in out.notes[0]
    fresh_enough = world.hourly_pm[world.hourly_pm.index < ISSUE - 2 * DAY]  # newest: ISSUE - 3
    assert (
        len(
            fc.forecast_city(
                CFG, city_data(fresh_enough), weather, ISSUE, NOW, live_weather=live
            ).rows
        )
        == 3
    )


def test_a_city_with_no_readings_at_all_says_so(weather):
    empty = qc.city_hourly(pd.DataFrame({"hour": [], "sensor_id": [], "value": []}), 2)
    out = fc.forecast_city(CFG, city_data(empty), weather, ISSUE, NOW)
    assert out.rows.empty and out.notes == ["no PM2.5 readings yet"]


def test_a_missing_yesterday_leaves_persistence_empty_but_still_forecasts(world, weather, live):
    hourly = world.hourly_pm[
        (world.hourly_pm.index < ISSUE - DAY) | (world.hourly_pm.index >= ISSUE)
    ]
    out = fc.forecast_city(CFG, city_data(hourly), weather, ISSUE, NOW, live_weather=live)
    assert (
        len(out.rows) == 3
        and out.rows["persistence"].isna().all()
        and out.rows["p50"].notna().all()
    )


# -- calibration -----------------------------------------------------------------------------------


def backtest_like(
    n=100, y=100.0, low=10.0, median=15.0, high=20.0, lead=0, city="kolkata", end=ISSUE
):
    issue = pd.date_range(end=end - (lead + 1) * DAY, periods=n, freq="D").astype("datetime64[ns]")
    return pd.DataFrame(
        {
            "city": city, "lead": lead, "issue_date": issue, "target_date": issue + lead * DAY,
            "y": y, "gbm_p10": low, "gbm_p50": median, "gbm_p90": high,
        }
    )  # fmt: skip


def test_misses_in_the_past_widen_todays_range(world, weather, live, base):
    history = fc.calibration_history(
        pd.concat([backtest_like(lead=k) for k in (0, 1, 2)]), None, "kolkata"
    )
    out = fc.forecast_city(
        CFG, city_data(world.hourly_pm), weather, ISSUE, NOW, live_weather=live, history=history
    )
    rows = out.rows
    assert rows["calibrated"].all()
    assert (rows["p10"] <= rows["p10_raw"]).all() and (rows["p90"] > 1.5 * rows["p90_raw"]).all()
    assert (rows["p10_raw"] == base.rows["p10_raw"]).all()  # the model itself is untouched
    assert ((rows["p10"] <= rows["p50"]) & (rows["p50"] <= rows["p90"])).all()


@pytest.mark.leakage
def test_outcomes_not_yet_known_cannot_calibrate_a_forecast(world, weather, live):
    cfg = CFG
    known = backtest_like(n=60, lead=0)
    future = backtest_like(
        n=60, y=0.0, lead=0, end=ISSUE + 61 * DAY
    )  # outcomes lie after the issue day
    only_known = fc.calibration_history(known, None, "kolkata")
    both = fc.calibration_history(pd.concat([known, future]), None, "kolkata")
    data = city_data(world.hourly_pm)
    one = fc.forecast_city(cfg, data, weather, ISSUE, NOW, live_weather=live, history=only_known)
    two = fc.forecast_city(cfg, data, weather, ISSUE, NOW, live_weather=live, history=both)
    assert one.rows["p90"].iloc[0] == two.rows["p90"].iloc[0]


def test_the_offset_needs_enough_history_and_uses_only_the_latest_window():
    history = fc.calibration_history(backtest_like(n=29), None, "kolkata")
    assert fc.calibration_offset(history, 0, ISSUE, CFG) is None
    assert fc.calibration_offset(None, 0, ISSUE, CFG) is None
    assert fc.calibration_offset(history, 1, ISSUE, CFG) is None  # other lead: no rows
    window = CFG.backtest.calibration_window
    old_misses = backtest_like(n=window, y=1000.0)
    old_misses["issue_date"] -= window * DAY
    old_misses["target_date"] -= window * DAY
    recent_hits = backtest_like(n=window, y=15.0)
    both = fc.calibration_history(pd.concat([old_misses, recent_hits]), None, "kolkata")
    assert (
        fc.calibration_offset(both, 0, ISSUE, CFG) <= 0.0
    )  # the old misses are outside the window


def test_live_results_replace_backtest_rows_for_the_same_day_and_cities_stay_apart():
    backtest = pd.concat([backtest_like(n=5, y=100.0), backtest_like(n=5, city="delhi", y=7.0)])
    live = pd.DataFrame(
        {
            "city": "kolkata", "lead": 0, "y": 55.0,
            "issue_date": backtest["issue_date"].iloc[[-1]].to_numpy(),
            "target_date": backtest["target_date"].iloc[[-1]].to_numpy(),
            "p10_raw": 1.0, "p50": 2.0, "p90_raw": 3.0,
        }
    )  # fmt: skip
    history = fc.calibration_history(backtest, live, "kolkata")
    assert len(history) == 5 and history["issue_date"].is_monotonic_increasing
    last = history.iloc[-1]
    assert (last["y"], last["low"], last["median"], last["high"]) == (55.0, 1.0, 2.0, 3.0)
    assert (history.iloc[:-1]["y"] == 100.0).all()
    assert fc.calibration_history(None, None, "kolkata").empty


# -- the CAMS competitor ---------------------------------------------------------------------------


def days_before(n):
    return pd.date_range(end=ISSUE - DAY, periods=n, freq="D").astype("datetime64[ns]")


def test_cams_is_corrected_by_how_far_off_it_has_recently_been():
    observed = pd.Series(50.0, index=days_before(40))
    cams = pd.Series(25.0, index=days_before(40))
    assert fc.cams_bias_ratio(CFG, observed, cams, ISSUE) == pytest.approx(2.0)
    assert fc.cams_bias_ratio(CFG, observed, cams * 0.01, ISSUE) == CFG.cams.bias_ratio_bounds[1]
    assert fc.cams_bias_ratio(CFG, observed, cams * 1000, ISSUE) == CFG.cams.bias_ratio_bounds[0]


@pytest.mark.leakage
def test_cams_needs_enough_overlap_and_ignores_the_issue_day_and_later():
    observed = pd.Series(50.0, index=days_before(40))
    assert fc.cams_bias_ratio(CFG, observed, None, ISSUE) is None
    assert fc.cams_bias_ratio(CFG, observed, pd.Series(dtype="float64"), ISSUE) is None
    short = pd.Series(25.0, index=days_before(10))
    assert (
        fc.cams_bias_ratio(CFG, observed, short, ISSUE) is None
    )  # 10 of the 28 days is not enough
    tricky = pd.Series(25.0, index=days_before(40))
    tricky.loc[ISSUE] = 1.0
    observed.loc[ISSUE] = 1e6
    assert fc.cams_bias_ratio(CFG, observed, tricky, ISSUE) == pytest.approx(2.0)


def test_the_cams_forecast_is_stored_raw_and_corrected(world, weather, live):
    hours = pd.date_range(ISSUE - 3 * DAY, ISSUE + 3 * DAY, freq="3h").astype("datetime64[ns]")
    hourly = pd.Series(30.0, index=pd.DatetimeIndex(hours, name="hour"), name="pm25")
    history = pd.Series(10.0, index=days_before(60))
    out = fc.forecast_city(
        CFG, city_data(world.hourly_pm), weather, ISSUE, NOW,
        live_weather=live, cams_history=history, cams_hourly=hourly,
    )  # fmt: skip
    rows = out.rows
    assert (rows["cams_raw"] == 30.0).all()
    ratio = fc.cams_bias_ratio(CFG, world.daily.loc[days_before(60)], history, ISSUE)
    assert ratio is not None and rows["cams_corrected"].to_numpy() == pytest.approx(30.0 * ratio)


def test_a_cams_day_with_too_few_values_is_left_out(world, weather, live):
    hours = pd.DatetimeIndex(
        [ISSUE + pd.Timedelta(hours=h) for h in (0, 3, 6)], name="hour"
    )  # 3 of 8 values
    hourly = pd.Series(30.0, index=hours.astype("datetime64[ns]"), name="pm25")
    out = fc.forecast_city(
        CFG, city_data(world.hourly_pm), weather, ISSUE, NOW, live_weather=live, cams_hourly=hourly
    )
    assert out.rows["cams_raw"].isna().all()


def test_live_weather_is_summarised_per_day_or_missing():
    assert fc.live_weather_daily(None) is None
    assert fc.live_weather_daily(pd.DataFrame()) is None
    world = generate(start="2026-03-01", end="2026-03-12", seed=1)
    daily = fc.live_weather_daily(world.hourly_weather[0])
    assert len(daily) == 12 and daily["t2m_mean"].notna().all()
