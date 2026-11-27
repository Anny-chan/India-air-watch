import numpy as np
import pandas as pd
import pytest

from airwatch import features as f
from airwatch.weather import WX_FEATURES
from tests.helpers import make_config
from tests.synthetic import generate

DIWALI = [pd.Timestamp("2024-10-31"), pd.Timestamp("2025-10-20")]


@pytest.fixture(scope="module")
def world():
    return generate(seed=3, diwali=("2024-10-31", "2025-10-20"))


def table_of(world, lead=0, **kwargs):
    return f.build_table(
        kwargs.pop("daily", world.daily),
        kwargs.pop("hourly", world.hourly_pm["pm25"]),
        kwargs.pop("weather", world.wx_daily(f.vintage_for_lead(lead))),
        lead,
        DIWALI,
        **kwargs,
    )


@pytest.mark.leakage
def test_a_lead_uses_the_forecast_made_one_day_further_ahead_than_the_lead():
    assert [f.vintage_for_lead(k) for k in (0, 1, 2)] == [1, 2, 3]


def test_the_target_is_the_day_that_many_days_after_the_issue_day(world):
    for lead in (0, 1, 2):
        table = table_of(world, lead)
        assert (table["target_date"] - table.index == pd.Timedelta(days=lead)).all()
        day = pd.Timestamp("2025-03-10")
        assert table.loc[day, "y"] == world.daily[day + pd.Timedelta(days=lead)]


@pytest.mark.leakage
@pytest.mark.parametrize("lead", [0, 1, 2])
def test_nothing_that_happens_on_or_after_the_issue_day_changes_the_features(world, lead):
    """The leakage test: wreck every observation from day D onwards; the row for D must not move."""
    issue = pd.Timestamp("2025-06-15")
    clean = table_of(world, lead)

    daily = world.daily.copy()
    hourly = world.hourly_pm["pm25"].copy()
    daily[daily.index >= issue] = 9999.0
    hourly[hourly.index >= issue] = 9999.0
    wrecked = table_of(world, lead, daily=daily, hourly=hourly)

    columns = f.PM_FEATURES + f.CALENDAR_FEATURES + WX_FEATURES
    before = clean.loc[:issue, columns]
    after = wrecked.loc[:issue, columns]
    pd.testing.assert_frame_equal(before, after)
    # ... while the rows after D really do see the wrecked data (else the test proves nothing).
    assert (wrecked.loc[issue + pd.Timedelta(days=1), "pm_lag1"]) == 9999.0


@pytest.mark.leakage
def test_cutting_the_data_off_at_the_issue_day_gives_the_same_features(world):
    issue = pd.Timestamp("2025-06-15")
    full = table_of(world)
    cut = table_of(world, through=issue)
    assert cut.index.max() == issue
    pd.testing.assert_frame_equal(full.loc[:issue, f.FEATURES_ALL], cut[f.FEATURES_ALL])


def test_pm_features_are_what_they_say(world):
    issue = pd.Timestamp("2025-06-15")
    daily = world.daily
    row = table_of(world).loc[issue]
    yesterday = daily[issue - pd.Timedelta(days=1)]
    assert row["pm_lag1"] == yesterday
    assert row["pm_lag2"] == daily[issue - pd.Timedelta(days=2)]
    assert row["pm_mean3"] == pytest.approx(
        daily[issue - pd.Timedelta(days=3) : issue - pd.Timedelta(days=1)].mean()
    )
    assert row["pm_mean7"] == pytest.approx(
        daily[issue - pd.Timedelta(days=7) : issue - pd.Timedelta(days=1)].mean()
    )
    assert row["pm_mean30"] == pytest.approx(
        daily[issue - pd.Timedelta(days=30) : issue - pd.Timedelta(days=1)].mean()
    )
    assert row["pm_diff1"] == pytest.approx(row["pm_lag1"] - row["pm_lag2"])
    evening = world.hourly_pm["pm25"][issue - pd.Timedelta(hours=6) : issue - pd.Timedelta(hours=1)]
    assert row["pm_last6h"] == pytest.approx(evening.mean())


def test_a_missing_day_leaves_gaps_not_wrong_numbers(world):
    daily = world.daily.copy()
    daily[pd.Timestamp("2025-06-14")] = np.nan
    row = table_of(world, daily=daily).loc[pd.Timestamp("2025-06-15")]
    assert np.isnan(row["pm_lag1"]) and np.isnan(row["pm_diff1"])
    assert not np.isnan(row["pm_mean7"])  # the rolling mean skips the gap


@pytest.mark.leakage
def test_weather_of_the_target_day_comes_from_the_matching_forecast_age(world):
    issue = pd.Timestamp("2025-06-15")
    for lead in (0, 1, 2):
        row = table_of(world, lead).loc[issue]
        expected = world.wx_daily(lead + 1).loc[issue + pd.Timedelta(days=lead)]
        assert row[WX_FEATURES].astype(float).tolist() == pytest.approx(expected.tolist())


def test_missing_weather_gives_missing_features_not_zeros(world):
    table = table_of(world, weather=None)
    assert table[WX_FEATURES].isna().all().all()
    assert not f.usable_rows(table, with_weather=True).any()
    assert f.usable_rows(table, with_weather=False).any()


def test_diwali_offset_is_only_set_near_the_festival():
    dates = pd.DatetimeIndex(
        ["2024-10-25", "2024-10-26", "2024-10-31", "2024-11-02", "2024-11-06", "2025-10-19"]
    )
    out = f.calendar_features(dates, DIWALI)
    assert out["diwali_offset"].isna().tolist() == [True, False, False, False, True, False]
    assert out.loc["2024-10-26", "diwali_offset"] == -5
    assert out.loc["2024-10-31", "diwali_offset"] == 0
    assert out.loc["2025-10-19", "diwali_offset"] == -1
    assert f.calendar_features(dates, [])["diwali_offset"].isna().all()


def test_the_season_is_a_circle_so_new_year_is_next_to_new_year():
    out = f.calendar_features(pd.DatetimeIndex(["2024-12-31", "2025-01-01", "2025-07-01"]), [])
    assert out.loc["2024-12-31", "doy_sin"] == pytest.approx(
        out.loc["2025-01-01", "doy_sin"], abs=0.03
    )
    assert out.loc["2025-07-01", "doy_cos"] < -0.9
    assert out["dow"].tolist() == [1, 2, 1]


def test_the_shipped_configuration_feeds_the_feature_table(world):
    cfg = make_config()
    table = f.build_table(
        world.daily, world.hourly_pm["pm25"], world.wx_daily(1), 0, cfg.diwali_days
    )
    assert list(table.columns)[: len(f.FEATURES_ALL)] == f.FEATURES_ALL
    assert table.index.name == "issue_date" and table.index.is_unique
