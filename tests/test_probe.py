import json
from pathlib import Path

import pandas as pd

from airwatch import probe
from airwatch.cli import main
from airwatch.timeutil import IST_OFFSET
from tests.helpers import (
    FakeResponse,
    FakeSession,
    hourly_payload,
    make_config,
    openaq_hour,
    openaq_location,
    openaq_page,
)

CFG = make_config()
NOW = pd.Timestamp("2026-11-27 09:20")
SECRET = "super-secret-key"


def serve(url: str, params: dict) -> FakeResponse:
    if url.endswith("/locations"):
        stations = [
            openaq_location(1, "Alipore", [(11, "pm25")]),
            openaq_location(2, "Bidhannagar", [(21, "pm25")]),
        ]
        return FakeResponse(
            200, openaq_page(stations), headers={"x-ratelimit-limit": "60", "x-ratelimit-used": "1"}
        )
    if url.endswith("/hours"):
        start = pd.Timestamp(params["datetime_from"]).tz_localize(None) + IST_OFFSET
        stop = pd.Timestamp(params["datetime_to"]).tz_localize(None) + IST_OFFSET
        hours = pd.date_range(start.floor("h"), stop.floor("h") - pd.Timedelta(hours=1), freq="h")
        return FakeResponse(200, openaq_page([openaq_hour(str(h), 80.0 + h.hour) for h in hours]))
    if "air-quality" in url:
        past, ahead = params["past_days"], params["forecast_days"]
        start = NOW.normalize() - pd.Timedelta(days=past)
        return FakeResponse(200, hourly_payload(str(start), (past + ahead) * 24, {"pm2_5": 30.0}))
    if "previous-runs" in url:
        columns = {name: 20.0 for name in params["hourly"].split(",")}
        if "past_days" in params:  # the form in Open-Meteo's own example
            first = NOW.normalize() - pd.Timedelta(days=params["past_days"])
            hours = (params["past_days"] + params["forecast_days"]) * 24
            return FakeResponse(200, hourly_payload(str(first), hours, columns))
        first, last = pd.Timestamp(params["start_date"]), pd.Timestamp(params["end_date"])
        hours = int((last - first).days + 1) * 24
        return FakeResponse(200, hourly_payload(str(first), hours, columns))
    columns = {name: 20.0 for name in params["hourly"].split(",")}
    return FakeResponse(
        200, hourly_payload(str(NOW.normalize()), params["forecast_days"] * 24, columns)
    )


def test_every_step_runs_through_the_projects_own_clients_and_is_recorded(tmp_path):
    report = probe.run_probe(CFG, "kolkata", tmp_path, NOW, session=FakeSession(serve))
    assert report["all_ok"], {k: v.get("error") for k, v in report["steps"].items() if not v["ok"]}
    assert list(report["steps"]) == [
        "openaq_stations", "openaq_recent_hours", "openaq_long_window", "meteo_previous_runs",
        "meteo_previous_runs_past_days", "meteo_archive_depth", "meteo_forecast", "cams_history",
        "cams_forecast",
    ]  # fmt: skip
    assert report["steps"]["openaq_stations"]["stations"] == 2
    assert report["steps"]["openaq_recent_hours"]["sensors"]["11"]["rows"] == 4 * 24 + 9
    assert report["steps"]["meteo_previous_runs"]["rows"] == 11 * 24
    past_days = report["steps"]["meteo_previous_runs_past_days"]
    assert past_days["rows"] == 8 * 24 and "temperature_2m_previous_day1" in past_days["columns"]
    assert report["steps"]["cams_history"]["rows"] == 93 * 24
    first = tmp_path / "raw" / report["requests"][0]["file"].split("/")[-1]
    assert json.loads(first.read_text())["results"][0]["name"] == "Alipore"
    assert report["requests"][0]["headers"]["x-ratelimit-limit"] == "60"
    assert (tmp_path / "report.json").exists() and "OK   openaq_stations" in (
        tmp_path / "SUMMARY.md"
    ).read_text()


def test_a_failing_step_is_recorded_and_the_others_still_run(tmp_path):
    def broken(url, params):
        if "previous-runs" in url:
            return FakeResponse(
                400, {"error": True, "reason": "start_date is out of range"}, text="out of range"
            )
        return serve(url, params)

    report = probe.run_probe(CFG, "kolkata", tmp_path, NOW, session=FakeSession(broken))
    assert not report["all_ok"]
    assert (
        not report["steps"]["meteo_previous_runs"]["ok"]
        and "400" in report["steps"]["meteo_previous_runs"]["error"]
    )
    assert report["steps"]["meteo_forecast"]["ok"] and report["steps"]["openaq_stations"]["ok"]


def test_without_stations_the_download_steps_fail_with_a_clear_reason(tmp_path):
    def empty(url, params):
        return (
            FakeResponse(200, openaq_page([])) if url.endswith("/locations") else serve(url, params)
        )

    report = probe.run_probe(CFG, "kolkata", tmp_path, NOW, session=FakeSession(empty))
    assert report["steps"]["openaq_stations"]["stations"] == 0
    assert "no stations" in report["steps"]["openaq_recent_hours"]["error"]


def test_the_api_key_never_reaches_the_saved_files(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAQ_API_KEY", SECRET)
    session = FakeSession(serve)
    probe.run_probe(CFG, "kolkata", tmp_path, NOW, session=session)
    assert any(
        call["headers"].get("X-API-Key") == SECRET for call in session.calls
    )  # it was sent...
    saved = "".join(p.read_text() for p in tmp_path.rglob("*") if p.is_file())
    assert SECRET not in saved  # ...but not recorded


def test_the_command_line_exit_code_follows_the_result(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(probe.requests, "Session", lambda: FakeSession(serve))
    config = Path(__file__).resolve().parent.parent / "config.yaml"
    code = main(
        ["--root", str(tmp_path), "--config", str(config), "probe", "--out", str(tmp_path / "out")]
    )
    assert code == 0 and "ok   openaq_stations" in capsys.readouterr().out
    assert (tmp_path / "out" / "report.json").exists()
