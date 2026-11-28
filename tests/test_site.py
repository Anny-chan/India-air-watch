import json
import re
import shutil
import subprocess
from importlib import resources
from types import SimpleNamespace

import pandas as pd
import pytest

from airwatch.pipeline import run_daily
from airwatch.site import MARKER, SERIES_DAYS, build_data, build_site, render_html, repo_url
from airwatch.store import Store
from tests.fakes import StubLLM
from tests.pipeline_world import CFG, DAY, DAY1, HOUR, advance, clients


@pytest.fixture(scope="module")
def week(first_day, worlds, tmp_path_factory):
    """The pipeline's first day plus three more mornings: forecasts, scored forecasts, advice."""
    root = tmp_path_factory.mktemp("week")
    shutil.copytree(first_day.root, root / "p")
    store = Store(root / "p")
    openaq, meteo = clients(worlds, DAY1)
    now = DAY1
    for step in (1, 2, 3):
        now = DAY1 + step * DAY
        advance(openaq, meteo, now)
        run_daily(CFG, store, openaq, meteo, StubLLM(), now)
    return SimpleNamespace(store=store, now=now)


def asset(name):
    return (resources.files("airwatch") / "assets" / name).read_text(encoding="utf-8")


# -- the data the page reads ---------------------------------------------------------------------


def test_the_data_holds_what_the_page_needs(week):
    data = build_data(CFG, week.store, week.now)
    meta = data["meta"]
    assert meta["generated_at"] == "2026-03-13 09:15" and meta["issue_date"] == "2026-03-13"
    assert meta["issued_at"] == "2026-03-13 09:15"
    assert meta["leads"] == [0, 1, 2] and meta["languages"] == ["en", "bn", "hi"]
    assert meta["interval"] == 0.8 and meta["demo"] is False
    assert [b["name"] for b in meta["bands"]] == [
        "Good",
        "Satisfactory",
        "Moderate",
        "Poor",
        "Very Poor",
        "Severe",
    ]
    assert [b["lo"] for b in meta["bands"]] == [0, 30, 60, 90, 120, 250]
    assert meta["bands"][-1]["hi"] is None
    kolkata = data["cities"][0]
    assert [c["id"] for c in data["cities"]] == ["kolkata", "delhi", "bengaluru"]
    assert [d["lead"] for d in kolkata["days"]] == [0, 1, 2]
    assert [d["date"] for d in kolkata["days"]] == ["2026-03-13", "2026-03-14", "2026-03-15"]
    assert set(kolkata["advisories"]) == {"en", "bn", "hi"} and kolkata["name_bn"] == "কলকাতা"
    assert data["status"]["overall"] in {"ok", "warn"} and data["status"]["checks"]


def test_the_data_says_which_days_the_replay_covers_and_whether_it_has_a_winter(week):
    backtest = build_data(CFG, week.store, week.now)["backtest"]
    summary = week.store.reports / "backtest" / "summary.json"
    cities = json.loads(summary.read_text())["cities"]
    firsts = [m["first_target"] for leads in cities.values() for m in leads.values() if m["n"]]
    lasts = [m["last_target"] for leads in cities.values() for m in leads.values() if m["n"]]
    assert backtest["first_day"] == min(firsts) and backtest["last_day"] == max(lasts)
    assert backtest["season_note"].startswith("The replay ")


def test_without_a_replay_the_page_gets_no_period_and_no_note(tmp_path):
    empty = build_data(CFG, Store(tmp_path), pd.Timestamp("2026-03-13 09:15"))["backtest"]
    assert empty["first_day"] is None and empty["season_note"] is None


def test_the_recent_series_joins_the_replay_and_the_live_forecasts(week):
    rows = build_data(CFG, week.store, week.now)["cities"][0]["series"]["1"]
    assert all(len(row) == 6 for row in rows) and len(rows) <= SERIES_DAYS
    dates = [row[0] for row in rows]
    assert dates == sorted(set(dates))  # one row per day, oldest first
    by_date = {row[0]: row for row in rows}
    # tomorrow's forecast: saved today, nothing measured yet
    date, measured, low, median, high, live = by_date["2026-03-14"]
    assert measured is None and live == 1 and low <= median <= high
    # a day of the replay: measured, with a forecast made without hindsight
    replay = by_date["2026-03-01"]
    assert replay[1] is not None and replay[2] <= replay[3] <= replay[4] and replay[5] == 0
    # a day between the replay and the first live forecast keeps its measured value
    assert by_date["2026-03-10"][1] is not None and by_date["2026-03-10"][2:5] == [None] * 3
    # a live forecast whose day has been measured and scored carries both
    assert by_date["2026-03-11"][5] == 1 and by_date["2026-03-11"][1] is not None
    # one still waiting for its measurement (days are scored two days later) has none yet
    assert by_date["2026-03-12"][5] == 1 and by_date["2026-03-12"][1] is None


def test_the_track_record_is_included(week):
    data = build_data(CFG, week.store, week.now)
    skill = data["backtest"]["cities"]["kolkata"]["1"]["skill_vs_persistence"]["gbm"]
    assert set(skill) == {"value", "ci_low", "ci_high"} and skill["ci_low"] <= skill["ci_high"]
    assert data["backtest"]["generated_at"] == "2026-03-10 09:15"
    assert data["live"]["kolkata"]["0"]["n"] >= 1


def test_the_page_shows_when_the_forecasts_were_saved_not_when_the_last_run_finished(
    first_day, project
):
    store, openaq, meteo = project
    openaq.until, meteo.now = first_day.openaq.until, first_day.meteo.now
    later = DAY1 + 8 * HOUR
    run_daily(CFG, store, openaq, meteo, StubLLM(), later)  # finds all nine already saved
    meta = build_data(CFG, store, later)["meta"]
    assert meta["generated_at"] == "2026-03-10 17:15"  # the run that has just finished
    assert meta["issued_at"] == "2026-03-10 09:15"  # the ledger still holds the first forecasts


def test_the_data_is_strict_json(week):
    json.dumps(build_data(CFG, week.store, week.now), allow_nan=False)  # no NaN or infinity


def test_an_empty_project_still_gives_a_complete_set_of_files(tmp_path):
    store = Store(tmp_path)
    index = build_site(CFG, store, DAY1, out=tmp_path / "site")
    data = json.loads((tmp_path / "site" / "data.json").read_text(encoding="utf-8"))
    assert index.exists() and data["meta"]["generated_at"] is None
    assert data["meta"]["issued_at"] is None
    assert all(c["days"] == [] and set(c["series"]) == {"0", "1", "2"} for c in data["cities"])
    assert not (tmp_path / "site" / "ledger").exists()  # nothing to copy yet


def test_the_repository_link_comes_from_the_environment():
    assert repo_url({"GITHUB_REPOSITORY": "someone/else"}) == "https://github.com/someone/else"
    assert repo_url({}) == "https://github.com/Anny-chan/India-air-watch"


# -- the page ----------------------------------------------------------------------------------


def test_text_in_the_data_cannot_break_out_of_the_page():
    nasty = "</script><script>alert(1)</script><!-- x"
    data = {"cities": [{"advisories": {"en": {"text": nasty, "source": "template"}}}], "n": 1}
    html = render_html(data)
    blob = re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S)
    assert "<script>alert(1)" not in html and "<!--" not in blob.group(1)
    assert json.loads(blob.group(1)) == data  # and the browser reads back exactly what was put in


def test_the_template_is_filled_in_one_pass(week):
    html = render_html(build_data(CFG, week.store, week.now))
    assert not MARKER.search(html)
    assert len(MARKER.findall(asset("page.html"))) == 3
    assert not MARKER.search(asset("page.css")) and not MARKER.search(asset("page.js"))
    assert "<title>India Air Watch</title>" in html and "কলকাতা" in html


def test_the_page_asks_no_other_site_for_anything(week):
    html = render_html(build_data(CFG, week.store, week.now))
    tags = "script|link|img|iframe|source|video|audio"
    loads = rf"<(?:{tags})\b[^>]*\b(?:src|href)\s*=\s*[\"']?(?:https?:)?//"
    assert not re.search(loads, html, re.I)
    assert "@import" not in html and not re.search(r"url\(\s*[\"']?(?:https?:)?//", html)
    for call in ("fetch(", "XMLHttpRequest", "sendBeacon", "WebSocket", "EventSource", "import("):
        assert call not in asset("page.js")


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_script_is_valid_javascript(tmp_path):
    script = tmp_path / "page.js"
    script.write_text(asset("page.js"), encoding="utf-8")
    result = subprocess.run(["node", "--check", str(script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_the_site_folder_has_everything_a_deployment_needs(week, tmp_path):
    out = tmp_path / "site"
    index = build_site(CFG, week.store, week.now, out=out, demo=True)
    assert index == out / "index.html" and (out / ".nojekyll").exists()
    data = json.loads((out / "data.json").read_text(encoding="utf-8"))
    assert data == json.loads(json.dumps(build_data(CFG, week.store, week.now, demo=True)))
    assert data["meta"]["demo"] is True
    for name in ("forecasts.csv", "outcomes.csv", "advisories.csv"):
        assert (out / "ledger" / name).read_bytes() == (week.store.ledger / name).read_bytes()
