import json
import shutil
from types import SimpleNamespace

import pandas as pd
import pytest

from airwatch import ledger
from airwatch.pipeline import TooEarly, build_latest, run_daily
from airwatch.reports import (
    load_backtest_predictions,
    load_backtest_summary,
    load_latest,
    load_status,
)
from airwatch.store import Store
from tests.fakes import FakeMeteo, FakeOpenAQ, StubLLM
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


@pytest.fixture(scope="module")
def worlds():
    return {
        city.id: generate("2024-10-01", "2026-05-31", seed=i, diwali=("2024-10-31", "2025-10-20"))
        for i, city in enumerate(CFG.cities)
    }


def clients(worlds, now):
    return FakeOpenAQ(worlds, now), FakeMeteo(worlds, CFG.cities, now)


def advance(openaq, meteo, now):
    openaq.until = now.floor("h")
    meteo.now = now


@pytest.fixture(scope="module")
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


def test_the_first_day_downloads_forecasts_scores_and_reports(first_day):
    store, openaq, result = first_day.store, first_day.openaq, first_day.result
    assert result.errors == [] and result.status["overall"] == "ok", result.status["checks"]
    assert result.backtest_ran and result.forecasts_added == 9 and result.outcomes_added > 1000
    forecasts = ledger.load_forecasts(store)
    assert len(forecasts) == 9 and set(forecasts["city"]) == {"kolkata", "delhi", "bengaluru"}
    assert (forecasts["issue_date"] == pd.Timestamp("2026-03-10")).all()
    assert sorted(set(forecasts["lead"])) == [0, 1, 2]
    assert (
        forecasts["weather_used"].all() and forecasts["calibrated"].all()
    )  # the backtest calibrated them
    assert forecasts["cams_corrected"].notna().all() and forecasts["persistence"].notna().all()
    assert (forecasts["p10"] <= forecasts["p50"]).all() and (
        forecasts["p50"] <= forecasts["p90"]
    ).all()
    assert openaq.hour_calls > 100


def test_each_forecast_can_be_audited_from_the_stored_files(first_day):
    store = first_day.store
    row = ledger.load_forecasts(store).iloc[0]
    inputs = json.loads(row["features"])
    assert inputs["n_train"] >= 150 and "pm_lag1" in inputs
    assert (store.data / "raw" / "openaq" / "kolkata").is_dir()
    assert (store.data / "weather" / "kolkata.csv").exists() and (
        store.data / "cams" / "kolkata.csv"
    ).exists()


def test_the_backtest_is_saved_for_the_dashboard_and_for_calibration(first_day):
    store = first_day.store
    predictions = load_backtest_predictions(store)
    assert set(predictions["city"]) == {"kolkata", "delhi", "bengaluru"} and set(
        predictions["lead"]
    ) == {0, 1, 2}
    assert predictions["target_date"].max() < pd.Timestamp("2026-03-10")  # nothing from the future
    summary = load_backtest_summary(store)
    gbm = summary["cities"]["kolkata"]["0"]["models"]["gbm"]
    assert gbm["mae"] > 0 and summary["generated_at"] == "2026-03-10 09:15"
    assert summary["settings"]["min_train_days"] == 200


def test_the_latest_report_has_forecasts_and_advisories_in_three_languages(first_day):
    store, result = first_day.store, first_day.result
    latest = load_latest(store)
    kolkata = latest["cities"]["kolkata"]
    assert latest["issue_date"] == "2026-03-10" and len(kolkata["days"]) == 3
    assert [d["date"] for d in kolkata["days"]] == ["2026-03-10", "2026-03-11", "2026-03-12"]
    assert kolkata["days"][0]["band_name"] in {
        "Good",
        "Satisfactory",
        "Moderate",
        "Poor",
        "Very Poor",
        "Severe",
    }
    assert set(kolkata["advisories"]) == {"en", "bn", "hi"}
    assert kolkata["name_bn"] == "কলকাতা"
    assert load_status(store)["overall"] == result.status["overall"]


def test_a_model_text_is_used_only_where_it_passes_the_checks(first_day):
    store, llm = first_day.store, first_day.llm
    texts = ledger.load_advisories(store)
    mine = texts[texts["city"] == "kolkata"].set_index("lang")
    assert mine.loc["en", "source"] == "llm:stub-model"  # the stub's English notice is faithful
    assert (
        mine.loc["bn", "source"] == "template" and mine.loc["hi", "source"] == "template"
    )  # wrong script
    assert llm.calls == 9  # one attempt per city and language


def test_running_the_same_morning_again_changes_nothing(first_day, project):
    store, openaq, meteo = project
    openaq.until, meteo.now = first_day.openaq.until, first_day.meteo.now
    files = {
        name: (store.ledger / name).read_bytes() for name in ("forecasts.csv", "advisories.csv")
    }
    llm = StubLLM()
    again = run_daily(CFG, store, openaq, meteo, llm, DAY1 + 4 * HOUR)
    assert again.forecasts_added == 0 and not again.backtest_ran and llm.calls == 0
    assert {name: (store.ledger / name).read_bytes() for name in files} == files


def test_the_next_days_are_added_and_old_forecasts_get_scored(project):
    store, openaq, meteo = project
    for step in (1, 2, 3):
        now = DAY1 + step * DAY
        advance(openaq, meteo, now)
        result = run_daily(CFG, store, openaq, meteo, None, now)
        assert result.forecasts_added == 9 and not result.backtest_ran and result.errors == []
    forecasts = ledger.load_forecasts(store)
    assert forecasts["issue_date"].nunique() == 4 and len(forecasts) == 36
    scored = ledger.scored(store)
    assert not scored.empty and scored["target_date"].max() <= pd.Timestamp("2026-03-11")
    assert (scored["issue_date"] <= scored["target_date"]).all()
    card = ledger.scorecard(scored, CFG)
    assert card["kolkata"]["0"]["n"] >= 1 and card["kolkata"]["0"]["models"]["model"]["mae"] > 0
    assert load_status(store)["overall"] in {"ok", "warn"}


# -- things going wrong ------------------------------------------------------------------------


def checks_of(result, name, scope=None):
    return [
        c
        for c in result.status["checks"]
        if c["name"] == name and (scope is None or c["scope"] == scope)
    ]


def test_one_city_failing_to_download_does_not_stop_the_others(project):
    store, openaq, meteo = project
    openaq.fail_cities = {"delhi"}
    result = run_daily(CFG, store, openaq, meteo, None, DAY1 + DAY)
    assert result.forecasts_added == 9  # Delhi's forecast still rests on the stored days
    assert checks_of(result, "download", "delhi")[0]["level"] == "fail"
    assert checks_of(result, "download", "kolkata")[0]["level"] == "ok"
    assert result.status["overall"] == "fail"


def test_a_refused_key_is_reported_and_forecasts_still_come_from_stored_data(project):
    store, openaq, meteo = project
    openaq.reject_key = True
    result = run_daily(CFG, store, openaq, meteo, None, DAY1 + DAY)
    assert result.errors == [
        "OpenAQ refused the API key; check the OPENAQ_API_KEY secret"
    ]  # said once
    assert {c["level"] for c in checks_of(result, "download")} == {"fail"}
    assert result.status["overall"] == "fail" and result.forecasts_added == 9


def test_without_a_live_weather_forecast_the_forecast_goes_ahead_and_warns(project):
    store, openaq, meteo = project
    meteo.fail_forecast = True
    result = run_daily(CFG, store, openaq, meteo, None, DAY1 + DAY)
    new = ledger.load_forecasts(store)
    new = new[new["issue_date"] == pd.Timestamp("2026-03-11")]
    assert len(new) == 9 and not new["weather_used"].any()
    assert {c["level"] for c in checks_of(result, "live_weather")} == {"warn"}
    assert result.status["overall"] == "warn"


def test_a_failing_cams_service_only_costs_the_comparison(project):
    store, openaq, meteo = project
    meteo.fail_cams = True
    result = run_daily(CFG, store, openaq, meteo, None, DAY1 + DAY)
    new = ledger.load_forecasts(store)
    new = new[new["issue_date"] == pd.Timestamp("2026-03-11")]
    assert len(new) == 9 and new["cams_raw"].isna().all() and new["p50"].notna().all()
    assert {c["level"] for c in checks_of(result, "cams")} == {"warn"}


def test_data_that_stops_arriving_first_warns_then_stops_the_forecasts(project):
    store, openaq, meteo = project
    openaq.fail_cities = {"kolkata"}  # no new Kolkata readings from now on
    levels, added = [], []
    for step in (1, 2, 3, 4, 5):
        now = DAY1 + step * DAY
        advance(openaq, meteo, now)
        result = run_daily(CFG, store, openaq, meteo, None, now)
        levels.append(checks_of(result, "data_freshness", "kolkata")[0]["level"])
        added.append(result.forecasts_added)
    # the newest stored complete day is 9 March, so on 11..15 March it is 2, 3, 4, 5, 6 days old
    assert levels == ["ok", "warn", "fail", "fail", "fail"]
    assert added == [9, 9, 6, 6, 6]  # Kolkata's forecasts stop once the data are older than 3 days
    assert result.status["overall"] == "fail"


def test_a_run_started_too_early_is_refused_unless_forced(project):
    store, openaq, meteo = project
    early = pd.Timestamp("2026-03-11 03:00")
    with pytest.raises(TooEarly, match="after 06:00"):
        run_daily(CFG, store, openaq, meteo, None, early)
    assert run_daily(CFG, store, openaq, meteo, None, early, force=True).forecasts_added == 9


def test_the_latest_report_of_a_day_without_forecasts_is_empty_not_wrong(tmp_path):
    latest = build_latest(CFG, Store(tmp_path), DAY1, None)
    assert latest["cities"]["delhi"]["days"] == [] and latest["cities"]["delhi"]["advisories"] == {}
