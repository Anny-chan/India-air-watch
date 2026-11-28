import json
import re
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


# When each PM2.5 sensor itself last reported (the location may report later than its sensor).
SENSOR_LAST = {11: "2026-11-21T03:00:00Z", 21: "2026-11-27T03:00:00Z"}


def sensor_item(sensor_id: int) -> dict:
    """One answer of ``/sensors/{id}`` as documented: dates, coverage and the latest value."""
    last = SENSOR_LAST[sensor_id]
    return {
        "id": sensor_id,
        "name": "pm25 µg/m³",
        "parameter": {"id": 2, "name": "pm25", "units": "µg/m³"},
        "datetimeFirst": {"utc": "2024-03-01T00:30:00Z"},
        "datetimeLast": {"utc": last},
        "coverage": {"observedCount": 5000, "percentComplete": 61.2},
        "latest": {"datetime": {"utc": last}, "value": 63.5},
    }


def serve(url: str, params: dict) -> FakeResponse:
    sensor = re.search(r"/sensors/(\d+)$", url)
    if sensor:
        return FakeResponse(200, openaq_page([sensor_item(int(sensor.group(1)))]))
    if url.endswith("/measurements"):
        return FakeResponse(200, openaq_page([{"value": 71.0, "period": {"label": "raw"}}]))
    if url.endswith("/locations"):
        stations = [
            openaq_location(1, "Alipore", [(11, "pm25")]),
            openaq_location(2, "Bidhannagar", [(21, "pm25")]),
        ]
        return FakeResponse(
            200, openaq_page(stations), headers={"x-ratelimit-limit": "60", "x-ratelimit-used": "1"}
        )
    if url.endswith("/hours"):
        if "datetime_from" not in params:  # no dates: the service starts from the oldest hours
            return FakeResponse(200, openaq_page([openaq_hour("2024-03-01 06:00", 90.0)]))
        start = pd.Timestamp(params["datetime_from"]).tz_localize(None) + IST_OFFSET
        stop = NOW.floor("h")
        if "datetime_to" in params:
            stop = pd.Timestamp(params["datetime_to"]).tz_localize(None) + IST_OFFSET
        hours = pd.date_range(start.floor("h"), stop.floor("h") - pd.Timedelta(hours=1), freq="h")
        rows = [openaq_hour(str(h), 80.0 + h.hour) for h in hours][: params.get("limit", 1000)]
        return FakeResponse(200, openaq_page(rows))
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
        "openaq_stations",
        "openaq_sensor_census",
        "openaq_active_stations",
        "openaq_hours_variants",
        "openaq_recent_hours",
        "openaq_long_window",
        "meteo_previous_runs",
        "meteo_previous_runs_past_days",
        "meteo_chunk_timing",
        "meteo_age_timing",
        "meteo_archive_depth",
        "meteo_forecast",
        "cams_history",
        "cams_forecast",
    ]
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


def test_sensors_that_reported_most_recently_are_tried_first(tmp_path):
    report = probe.run_probe(CFG, "kolkata", tmp_path, NOW, session=FakeSession(serve))
    census = report["steps"]["openaq_sensor_census"]
    assert census["pm25_sensors"] == 2 and census["errors"] == 0
    # sensor 21 reported this morning, sensor 11 six days ago
    assert census["last_reading_within_days"] == {"2": 1, "7": 2, "30": 2, "365": 2}
    assert [n["id"] for n in census["newest"]] == [21, 11]
    assert list(report["steps"]["openaq_recent_hours"]["sensors"]) == ["21", "11"]
    assert report["steps"]["openaq_long_window"]["sensor_id"] == 21
    table = "\n".join(report["tables"]["PM2.5 sensors and when each last reported"])
    assert "2026-11-27T03:00:00Z" in table
    assert "PM2.5 sensors and when each last reported" in (tmp_path / "SUMMARY.md").read_text()
    # only the first census answer is kept as a raw file (and none of the pipeline-style lookup)
    asked = [r for r in report["requests"] if re.search(r"/sensors/\d+$", r["url"])]
    assert [r["file"] is not None for r in asked] == [True, False, False, False]


def test_the_probe_also_runs_the_stations_lookup_exactly_as_the_pipeline_does(tmp_path):
    report = probe.run_probe(CFG, "kolkata", tmp_path, NOW, session=FakeSession(serve))
    active = report["steps"]["openaq_active_stations"]
    assert active["sensors"] == 2 and active["locations"] == 2
    assert active["by_provider"] == {"CPCB": 2}
    table = [k for k in report["tables"] if k.startswith("Stations the pipeline will use")]
    assert table and "2025-" not in "".join(report["tables"][table[0]])  # fake sensors start 2024
    assert "2024-03-01" in "".join(report["tables"][table[0]])


def test_the_weather_archive_is_timed_for_windows_of_different_length(tmp_path):
    report = probe.run_probe(CFG, "kolkata", tmp_path, NOW, session=FakeSession(serve))
    timing = report["steps"]["meteo_chunk_timing"]["window_days"]
    assert list(timing) == ["7", "30", "60", "120"]
    assert timing["120"]["rows"] == 120 * 24 and timing["7"]["rows"] == 7 * 24
    assert all("seconds" in v and "error" not in v for v in timing.values())


def test_the_weather_archive_is_also_timed_for_older_and_older_days(tmp_path):
    report = probe.run_probe(CFG, "kolkata", tmp_path, NOW, session=FakeSession(serve))
    timing = report["steps"]["meteo_age_timing"]["window_30_days_ending"]
    assert list(timing) == [
        "2026-10-31",
        "2026-03-31",
        "2025-09-30",
        "2025-03-31",
        "2024-09-30",
        "2024-03-31",
        "2024-03-31 again",
    ]
    assert all(v["rows"] == 30 * 24 and "error" not in v for v in timing.values())
    asked = [r for r in report["requests"] if r["params"].get("latitude") == "13.0827"]
    assert len(asked) == 7  # a place that is none of the three cities


def test_the_age_timing_gives_up_after_the_second_failure(tmp_path):
    def refuse_old(url, params):
        old_chennai = "previous-runs" in url and params.get("latitude") == "13.0827"
        if old_chennai and params["end_date"] <= "2025-09-30":
            return FakeResponse(500, {"error": True}, text="slow")
        return serve(url, params)

    report = probe.run_probe(CFG, "kolkata", tmp_path, NOW, session=FakeSession(refuse_old))
    timing = report["steps"]["meteo_age_timing"]["window_30_days_ending"]
    assert list(timing) == ["2026-10-31", "2026-03-31", "2025-09-30", "2025-03-31"]
    assert "error" in timing["2025-09-30"] and "error" in timing["2025-03-31"]


def test_the_timing_stops_at_the_first_window_that_fails(tmp_path):
    def slow(url, params):
        if "previous-runs" in url and "start_date" in params:
            first, last = pd.Timestamp(params["start_date"]), pd.Timestamp(params["end_date"])
            if (last - first).days + 1 >= 60:
                return FakeResponse(400, {"error": True, "reason": "too much"}, text="too much")
        return serve(url, params)

    report = probe.run_probe(CFG, "kolkata", tmp_path, NOW, session=FakeSession(slow))
    timing = report["steps"]["meteo_chunk_timing"]["window_days"]
    assert list(timing) == ["7", "30", "60"] and "400" in timing["60"]["error"]


def test_the_hours_are_also_asked_for_in_other_ways_to_find_what_works(tmp_path):
    report = probe.run_probe(CFG, "kolkata", tmp_path, NOW, session=FakeSession(serve))
    variants = report["steps"]["openaq_hours_variants"]
    assert variants["sensor_id"] == 21
    assert variants["hours_without_dates"]["rows_returned"] == 1
    assert variants["hours_last_7_days"]["rows_returned"] == 3
    assert variants["raw_measurements_last_7_days"]["rows_returned"] == 1
    assert '"value": 71.0' in variants["raw_measurements_last_7_days"]["first_row"]


def test_a_sensor_that_cannot_be_read_does_not_stop_the_census(tmp_path):
    def uneven(url, params):
        if url.endswith("/sensors/11"):
            return FakeResponse(404, {"detail": "not found"}, text="not found")
        return serve(url, params)

    report = probe.run_probe(CFG, "kolkata", tmp_path, NOW, session=FakeSession(uneven))
    census = report["steps"]["openaq_sensor_census"]
    assert census["ok"] and census["errors"] == 1 and census["pm25_sensors"] == 2
    assert report["steps"]["openaq_recent_hours"]["ok"]  # carries on with the sensor it could read
    table = "\n".join(report["tables"]["PM2.5 sensors and when each last reported"])
    assert "ERROR" in table and "404" in table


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
    for name in ("openaq_sensor_census", "openaq_hours_variants", "openaq_recent_hours"):
        assert not report["steps"][name]["ok"], name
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
