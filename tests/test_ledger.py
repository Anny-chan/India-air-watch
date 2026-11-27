import json

import numpy as np
import pandas as pd
import pytest

from airwatch import ledger
from airwatch.store import Store
from tests.helpers import make_config


def forecast_rows(issue="2026-06-01", city="kolkata", leads=(0, 1, 2), p50=60.0, **changes):
    issue = pd.Timestamp(issue)
    rows = []
    for lead in leads:
        row = {
            "issue_date": issue,
            "issued_at": issue + pd.Timedelta(hours=9, minutes=15),
            "city": city,
            "lead": lead,
            "target_date": issue + pd.Timedelta(days=lead),
            "model": "hgb-quantile",
            "calibrated": True,
            "weather_used": True,
            "p10_raw": p50 * 0.7,
            "p50": p50,
            "p90_raw": p50 * 1.4,
            "p10": p50 * 0.6,
            "p90": p50 * 1.6,
            "band": 1,
            "persistence": p50 + 20,
            "climatology": p50 - 5,
            "cams_raw": 20.0,
            "cams_corrected": 55.0,
            "features": '{"pm_lag1":61}',
            **changes,
        }
        rows.append(row)
    return pd.DataFrame(rows, columns=ledger.FORECAST_COLUMNS)


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path)


def test_a_new_ledger_is_empty_and_has_all_columns(store):
    frame = ledger.load_forecasts(store)
    assert frame.empty and list(frame.columns) == ledger.FORECAST_COLUMNS
    assert ledger.load_outcomes(store).empty
    assert ledger.scored(store).empty


def test_forecasts_are_appended_sorted_and_read_back_with_the_right_types(store):
    assert ledger.append_forecasts(store, forecast_rows("2026-06-02")) == 3
    assert ledger.append_forecasts(store, forecast_rows("2026-06-01", city="delhi")) == 3
    frame = ledger.load_forecasts(store)
    assert list(frame["issue_date"].astype(str).str[:10]) == ["2026-06-01"] * 3 + ["2026-06-02"] * 3
    assert (
        frame["issue_date"].dtype == "datetime64[ns]"
        and frame["target_date"].dtype == "datetime64[ns]"
    )
    assert frame["calibrated"].dtype == bool and frame["weather_used"].dtype == bool
    assert frame["issued_at"].iloc[0] == pd.Timestamp("2026-06-01 09:15")
    text = (store.ledger / "forecasts.csv").read_text()
    assert text.startswith(
        "issue_date,issued_at,city,lead,target_date,model,calibrated,weather_used,"
    )
    assert "\r" not in text


def test_a_forecast_that_is_already_written_is_never_changed(store):
    ledger.append_forecasts(store, forecast_rows(p50=60.0))
    before = (store.ledger / "forecasts.csv").read_text()
    assert ledger.append_forecasts(store, forecast_rows(p50=999.0)) == 0
    assert (store.ledger / "forecasts.csv").read_text() == before
    # a mixed batch adds only the genuinely new lines
    mixed = pd.concat(
        [forecast_rows(p50=999.0), forecast_rows("2026-06-02", p50=70.0)], ignore_index=True
    )
    assert ledger.append_forecasts(store, mixed) == 3
    frame = ledger.load_forecasts(store)
    assert frame.loc[frame["issue_date"] == "2026-06-01", "p50"].eq(60.0).all()
    assert frame.loc[frame["issue_date"] == "2026-06-02", "p50"].eq(70.0).all()


def test_appending_nothing_does_nothing(store):
    assert ledger.append_forecasts(store, forecast_rows().iloc[0:0]) == 0
    assert not (store.ledger / "forecasts.csv").exists()


def test_features_are_stored_as_compact_json_with_missing_values_as_null():
    text = ledger.features_json({"b": 2.0, "a": float("nan"), "c": 1.23456789})
    assert text == '{"a":null,"b":2.0,"c":1.2346}'
    assert json.loads(text)["a"] is None


# -- outcomes ---------------------------------------------------------------------------------


def daily_frame(start, values, n_hours=24):
    days = pd.date_range(start, periods=len(values), freq="D").astype("datetime64[ns]")
    return pd.DataFrame(
        {"pm25": values, "n_hours": n_hours}, index=pd.DatetimeIndex(days, name="date")
    )


def test_outcomes_are_final_only_after_the_waiting_period(store):
    daily = {"kolkata": daily_frame("2026-06-01", [50.0, 60.0, 70.0, 80.0])}
    added = ledger.update_outcomes(store, daily, pd.Timestamp("2026-06-05"), finalize_after_days=2)
    assert added == 3  # 1, 2 and 3 June; 4 June is not yet two days old
    out = ledger.load_outcomes(store)
    assert list(out["date"].dt.strftime("%Y-%m-%d")) == ["2026-06-01", "2026-06-02", "2026-06-03"]
    assert list(out["n_hours"]) == [24, 24, 24]


def test_outcomes_are_added_once_and_gaps_are_not_filled_in(store):
    daily = {"kolkata": daily_frame("2026-06-01", [50.0, np.nan, 70.0])}
    assert ledger.update_outcomes(store, daily, pd.Timestamp("2026-06-10"), 2) == 2
    assert ledger.update_outcomes(store, daily, pd.Timestamp("2026-06-10"), 2) == 0
    # a later correction of a stored day does not rewrite it
    daily["kolkata"].loc["2026-06-01", "pm25"] = 9999.0
    assert ledger.update_outcomes(store, daily, pd.Timestamp("2026-06-10"), 2) == 0
    assert ledger.load_outcomes(store)["pm25"].iloc[0] == 50.0
    # a new day is appended
    daily["kolkata"] = daily_frame("2026-06-01", [50.0, np.nan, 70.0, 75.0])
    assert ledger.update_outcomes(store, daily, pd.Timestamp("2026-06-10"), 2) == 1


def test_outcomes_of_several_cities_are_kept_apart(store):
    daily = {
        "kolkata": daily_frame("2026-06-01", [50.0]),
        "delhi": daily_frame("2026-06-01", [150.0]),
    }
    ledger.update_outcomes(store, daily, pd.Timestamp("2026-06-10"), 2)
    out = ledger.load_outcomes(store).set_index("city")["pm25"]
    assert out["kolkata"] == 50.0 and out["delhi"] == 150.0


# -- scoring ----------------------------------------------------------------------------------


@pytest.fixture
def scored_store(store):
    # forecasts for 1 and 2 June (three leads each); outcomes known for 1..3 June
    ledger.append_forecasts(store, forecast_rows("2026-06-01", p50=60.0))
    ledger.append_forecasts(store, forecast_rows("2026-06-02", p50=70.0))
    daily = {"kolkata": daily_frame("2026-06-01", [50.0, 80.0, 90.0, 100.0])}
    ledger.update_outcomes(store, daily, pd.Timestamp("2026-06-10"), 2)
    return store


def test_only_forecasts_with_a_known_outcome_are_scored(scored_store):
    frame = ledger.scored(scored_store)
    # outcomes exist for 1..4 June; forecasts target 1..3 (issued 1 June) and 2..4 (issued 2 June)
    assert len(frame) == 6
    assert frame["y"].notna().all()
    assert frame["target_date"].max() == pd.Timestamp("2026-06-04")
    first = frame[(frame["issue_date"] == "2026-06-01") & (frame["lead"] == 0)].iloc[0]
    assert (first["p50"], first["y"]) == (60.0, 50.0)


def test_the_scorecard_reports_errors_coverage_and_skill_per_city_and_lead(scored_store):
    cfg = make_config()
    card = ledger.scorecard(ledger.scored(scored_store), cfg)
    lead0 = card["kolkata"]["0"]
    # lead 0: issue 1 June (p50 60, y 50) and issue 2 June (p50 70, y 80)
    assert lead0["n"] == 2
    assert lead0["models"]["model"]["mae"] == pytest.approx(10.0)
    assert lead0["models"]["persistence"]["mae"] == pytest.approx(20.0)  # persistence is p50 + 20
    assert lead0["skill_vs_persistence"] == pytest.approx(0.5)
    assert lead0["first_target"] == "2026-06-01" and lead0["last_target"] == "2026-06-02"
    assert 0.0 <= lead0["interval_coverage"] <= 1.0
    assert set(lead0["band"]) == {"exact", "within_one"}
    assert set(card["kolkata"]) == {"0", "1", "2"}


def test_missing_competitors_are_left_out_of_the_scorecard(store):
    ledger.append_forecasts(
        store, forecast_rows(cams_raw=np.nan, cams_corrected=np.nan, persistence=np.nan)
    )
    ledger.update_outcomes(
        store,
        {"kolkata": daily_frame("2026-06-01", [50.0, 60.0, 70.0])},
        pd.Timestamp("2026-06-10"),
        2,
    )
    card = ledger.scorecard(ledger.scored(store), make_config())
    models = card["kolkata"]["0"]["models"]
    assert set(models) == {"model", "climatology"}
    assert "skill_vs_persistence" not in card["kolkata"]["0"]


def test_forecasts_without_an_outcome_yet_are_not_scored(store):
    ledger.append_forecasts(store, forecast_rows("2026-06-01"))
    ledger.update_outcomes(
        store, {"kolkata": daily_frame("2026-06-01", [50.0, 60.0])}, pd.Timestamp("2026-06-10"), 2
    )
    frame = ledger.scored(store)
    assert sorted(frame["target_date"].dt.strftime("%Y-%m-%d")) == [
        "2026-06-01",
        "2026-06-02",
    ]  # 3 June is still open
