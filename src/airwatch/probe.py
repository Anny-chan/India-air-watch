"""A one-off check of the real services, run from the project's own GitHub Actions.

The development sandbox cannot reach OpenAQ or Open-Meteo, so the first contact with the real
services happens in the repository's workflow. This module calls every endpoint the project uses,
once, for one city, through the project's own clients, and saves:

* ``raw/NN_*.json``    the answers exactly as the services sent them (cut at ~300 kB);
* ``report.json``      for each step: did our parser accept the answer, and what did it contain;
* ``SUMMARY.md``       the same in words.

Request headers (which hold the API key) are never recorded.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pandas as pd
import requests

from .clients import make_meteo, make_openaq
from .config import Config
from .http import HttpClient
from .openmeteo import OpenMeteo
from .store import atomic_write_text
from .timeutil import HOUR_FORMAT, day, ist_to_utc_text

log = logging.getLogger(__name__)

KEPT_HEADERS = ("content-type", "retry-after", "x-ratelimit-limit", "x-ratelimit-used")
MAX_BODY_BYTES = 300_000


class Recorder:
    """Stands in for a ``requests`` session: passes every call on and keeps the answers."""

    def __init__(self, out: Path, session: Any = None) -> None:
        self.out = out
        self.session = session or requests.Session()
        self.records: list[dict[str, Any]] = []
        self.keep_raw = True  # switched off while asking about dozens of sensors one by one

    def get(self, url: str, params=None, headers=None, timeout=None):
        started = time.monotonic()
        response = self.session.get(url, params=params, headers=headers, timeout=timeout)
        number = len(self.records) + 1
        body = response.text or ""
        parsed = urlparse(url)
        name = f"{number:02d}_{parsed.netloc.split('.')[0]}_{Path(parsed.path).name}.json"
        if self.keep_raw:
            raw = self.out / "raw" / name
            raw.parent.mkdir(parents=True, exist_ok=True)
            raw.write_text(body[:MAX_BODY_BYTES], encoding="utf-8")
        interesting = {
            k: v
            for k, v in response.headers.items()
            if k.lower() in KEPT_HEADERS or k.lower().startswith("x-ratelimit")
        }
        self.records.append(
            {
                "n": number,
                "url": url,
                "params": dict(params or {}),
                "status": response.status_code,
                "seconds": round(time.monotonic() - started, 2),
                "bytes": len(body),
                "truncated": len(body) > MAX_BODY_BYTES,
                "headers": interesting,
                "file": f"raw/{name}" if self.keep_raw else None,
            }
        )
        return response


def _describe_frame(frame: pd.DataFrame | pd.Series) -> dict[str, Any]:
    if isinstance(frame, pd.Series):
        frame = frame.to_frame()
    info: dict[str, Any] = {"rows": int(len(frame)), "columns": list(map(str, frame.columns))}
    if len(frame):
        info["first"] = str(frame.index.min())
        info["last"] = str(frame.index.max())
        info["share_missing"] = {
            str(c): round(float(frame[c].isna().mean()), 3) for c in frame.columns
        }
    return info


def _utc_of(block: Any) -> str | None:
    text = block.get("utc") if isinstance(block, dict) else None
    return str(text) if text else None


def _sensor_facts(item: dict[str, Any]) -> dict[str, Any]:
    """What OpenAQ says about one sensor itself (not about the location it sits in)."""
    latest = item.get("latest") if isinstance(item.get("latest"), dict) else {}
    coverage = item.get("coverage") if isinstance(item.get("coverage"), dict) else {}
    return {
        "first": _utc_of(item.get("datetimeFirst")),
        "last": _utc_of(item.get("datetimeLast")),
        "latest": _utc_of(latest.get("datetime")),
        "latest_value": latest.get("value"),
        "observed": coverage.get("observedCount"),
        "complete_pct": coverage.get("percentComplete"),
    }


def _short(value: Any, limit: int = 420) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)[:limit]


def _census_table(rows: list[dict[str, Any]]) -> list[str]:
    head = f"{'sensor':>7} {'location':>8} {'provider':<16} {'first (UTC)':<21} {'last (UTC)':<21}"
    lines = [head + f" {'obs':>7} {'compl%':>6}  name"]
    for row in rows:
        if "error" in row:
            lines.append(f"{row['id']:>7} {row['location_id']:>8} ERROR {row['error']}")
            continue
        lines.append(
            f"{row['id']:>7} {row['location_id']:>8} {row['provider'][:16]:<16} "
            f"{str(row['first']):<21} {str(row['last']):<21} "
            f"{str(row['observed']):>7} {str(row['complete_pct']):>6}  {row['name'][:40]}"
        )
    return lines


def run_probe(
    cfg: Config, city_id: str, out: Path, now: pd.Timestamp, session: Any = None
) -> dict[str, Any]:
    """Call each endpoint once for one city; never raises (failures are part of the report)."""
    city = cfg.city(city_id)
    out.mkdir(parents=True, exist_ok=True)
    recorder = Recorder(out, session)
    openaq = make_openaq(cfg, session=recorder)
    meteo = make_meteo(cfg, session=recorder)
    today = day(now)
    steps: dict[str, Any] = {}
    tables: dict[str, list[str]] = {}
    stations: list[Any] = []
    active: list[int] = []  # PM2.5 sensors that themselves reported lately, newest first

    def step(name: str, action: Callable[[], dict[str, Any]]) -> None:
        first_record = len(recorder.records)
        try:
            result = action()
            steps[name] = {"ok": True, **result}
        except Exception as error:  # the report must record every kind of failure
            steps[name] = {
                "ok": False,
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(limit=6),
            }
        steps[name]["requests"] = [r["n"] for r in recorder.records[first_record:]]
        log.info("probe %s: %s", name, "ok" if steps[name]["ok"] else steps[name]["error"])

    def find_stations() -> dict[str, Any]:
        stations.extend(openaq.discover(city))
        return {
            "stations": len(stations),
            "providers": sorted({s.provider for s in stations}),
            "sample": [
                {
                    "sensor_id": s.sensor_id,
                    "name": s.name,
                    "first": str(s.first_hour),
                    "last": str(s.last_hour),
                }
                for s in stations[:5]
            ],
        }

    def sensors_to_try(count: int) -> list[Any]:
        """Sensors that reported lately come first (see the census); otherwise the first few."""
        by_id = {s.sensor_id: s for s in stations}
        chosen = [by_id[i] for i in active[:count] if i in by_id]
        return chosen or stations[:count]

    def census() -> dict[str, Any]:
        """Ask every PM2.5 sensor for its own first and last reading. The station list only has
        the dates of the whole location, and a location holds many sensors (CO, NO2, PM10, ...),
        so a location can still report while its PM2.5 sensor has long been silent."""
        if not stations:
            raise RuntimeError("no stations were found, so there is nothing to ask about")
        rows: list[dict[str, Any]] = []
        item_keys: list[str] = []
        try:
            for number, station in enumerate(stations):
                recorder.keep_raw = number == 0  # one raw answer shows the shape of all of them
                base = {
                    "id": station.sensor_id,
                    "location_id": station.location_id,
                    "name": station.name,
                    "provider": station.provider,
                }
                try:
                    url = f"{openaq.base_url}/sensors/{station.sensor_id}"
                    payload = openaq.http.get_json(url, {})
                    found = (payload.get("results") or []) if isinstance(payload, dict) else []
                    item = found[0] if found else {}
                    item_keys = item_keys or sorted(item)
                    rows.append({**base, **_sensor_facts(item)})
                except Exception as error:  # one sensor failing must not hide the others
                    rows.append({**base, "error": f"{type(error).__name__}: {error}"[:200]})
        finally:
            recorder.keep_raw = True

        reported = sorted((r for r in rows if r.get("last")), key=lambda r: r["last"], reverse=True)
        active.extend(r["id"] for r in reported)
        hour = now.floor("h")
        cutoffs = {n: ist_to_utc_text(hour - pd.Timedelta(days=n)) for n in (2, 7, 30, 365)}
        recent = [r for r in reported if r["last"] >= cutoffs[7]]
        tables["PM2.5 sensors and when each last reported"] = _census_table(
            reported + [r for r in rows if "error" in r or not r.get("last")]
        )
        return {
            "pm25_sensors": len(rows),
            "errors": sum(1 for r in rows if "error" in r),
            "last_reading_within_days": {
                str(n): sum(1 for r in reported if r["last"] >= cut) for n, cut in cutoffs.items()
            },
            "providers_active_in_last_7_days": sorted({r["provider"] for r in recent}),
            "sensor_answer_keys": item_keys,
            "newest": [
                {k: r[k] for k in ("id", "first", "last", "latest", "latest_value")}
                for r in reported[:3]
            ],
        }

    def active_stations() -> dict[str, Any]:
        """The station list the way the pipeline builds it: only sensors that reported at some
        time since the history starts, each with its own first and last hour."""
        recorder.keep_raw = False  # dozens of small answers; the table below shows what matters
        try:
            found = openaq.discover(city, active_since=cfg.start)
        finally:
            recorder.keep_raw = True
        by_provider: dict[str, int] = {}
        for station in found:
            by_provider[station.provider] = by_provider.get(station.provider, 0) + 1
        tables["Stations the pipeline will use (history starts " + str(cfg.start.date()) + ")"] = [
            f"{s.sensor_id:>9} {s.location_id:>8} {s.provider[:16]:<16} {str(s.first_hour):<20} "
            f"{str(s.last_hour):<20} {s.name[:40]}"
            for s in found
        ]
        return {
            "sensors": len(found),
            "locations": len({s.location_id for s in found}),
            "by_provider": by_provider,
            "min_stations_needed": city.min_stations,
        }

    def hours_variants() -> dict[str, Any]:
        """Ask the sensor that reported most recently for its hours in several ways, to see which
        way gets rows: no dates, the last 7 days, and the raw (not hourly) measurements."""
        if not active:
            raise RuntimeError("no sensor with a reading date was found")
        sensor_id = active[0]
        base = f"{openaq.base_url}/sensors/{sensor_id}"
        week = ist_to_utc_text(today - pd.Timedelta(days=7))
        asks = {
            "hours_without_dates": ("hours", {"limit": 3}),
            "hours_last_7_days": ("hours", {"datetime_from": week, "limit": 3}),
            "raw_measurements_last_7_days": ("measurements", {"datetime_from": week, "limit": 3}),
        }
        result: dict[str, Any] = {"sensor_id": sensor_id}
        for label, (endpoint, params) in asks.items():
            try:
                payload = openaq.http.get_json(f"{base}/{endpoint}", params)
                rows = (payload.get("results") or []) if isinstance(payload, dict) else []
                meta = payload.get("meta") if isinstance(payload, dict) else {}
                result[label] = {
                    "found": (meta or {}).get("found"),
                    "rows_returned": len(rows),
                    "first_row": _short(rows[0]) if rows else None,
                }
            except Exception as error:
                result[label] = {"error": f"{type(error).__name__}: {error}"[:300]}
        return result

    def recent_hours() -> dict[str, Any]:
        if not stations:
            raise RuntimeError("no stations were found, so there is nothing to download")
        result = {}
        for station in sensors_to_try(3):
            frame = openaq.hours(station.sensor_id, today - pd.Timedelta(days=4), now.floor("h"))
            result[str(station.sensor_id)] = {
                "rows": int(len(frame)),
                "first": str(frame["hour"].min()) if len(frame) else None,
                "last": str(frame["hour"].max()) if len(frame) else None,
                "median": float(frame["value"].median()) if len(frame) else None,
            }
        return {"sensors": result}

    def long_window() -> dict[str, Any]:
        if not stations:
            raise RuntimeError("no stations were found")
        busiest = sensors_to_try(1)[0]
        span = cfg.openaq.chunk_days
        frame = openaq.hours(busiest.sensor_id, today - pd.Timedelta(days=span), today)
        return {
            "sensor_id": busiest.sensor_id,
            "window_days": span,
            **_describe_frame(frame.set_index("hour")),
        }

    def previous_runs() -> dict[str, Any]:
        frame = meteo.previous_runs(city.lat, city.lon, today - pd.Timedelta(days=10), today)
        return _describe_frame(frame)

    def previous_runs_past_days() -> dict[str, Any]:
        """The request form in Open-Meteo's own example (``past_days``). The project asks by
        dates instead; if that is refused, this step shows whether this form is accepted."""
        hourly_names = ["temperature_2m", "temperature_2m_previous_day1"]
        payload = meteo.http.get_json(
            cfg.weather.previous_runs_url,
            {
                "latitude": f"{city.lat:.4f}",
                "longitude": f"{city.lon:.4f}",
                "hourly": ",".join(hourly_names),
                "past_days": 7,
                "forecast_days": 1,
                "timezone": "Asia/Kolkata",
            },
        )
        hourly = payload.get("hourly", {}) if isinstance(payload, dict) else {}
        return {"columns": sorted(hourly), "rows": len(hourly.get("time", []))}

    def chunk_timing() -> dict[str, Any]:
        """How long does the archive of past forecasts take for windows of different length? The
        first history download timed out (30 s) on 120-day windows, so this measures instead of
        guessing. One try each, no retries, and it stops at the first window that fails."""
        patient = OpenMeteo(
            HttpClient(name="open-meteo-timing", session=recorder, timeout=150.0, retries=0),
            dataclasses.replace(cfg.weather, chunk_days=400),
        )
        end = pd.Timestamp("2025-12-31")
        result: dict[str, Any] = {}
        for days in (7, 30, 60, 120):
            started = time.monotonic()
            try:
                frame = patient.previous_runs(
                    city.lat, city.lon, end - pd.Timedelta(days=days - 1), end
                )
                result[str(days)] = {
                    "seconds": round(time.monotonic() - started, 1),
                    "rows": int(len(frame)),
                }
            except Exception as error:  # a timeout is the very thing being looked for
                result[str(days)] = {
                    "seconds": round(time.monotonic() - started, 1),
                    "error": f"{type(error).__name__}: {error}"[:200],
                }
                break
        return {"window_days": result}

    def age_timing() -> dict[str, Any]:
        """Is the archive slower for older days? The same 30-day window, newest to oldest, at a
        place nobody has asked about (Chennai), so that no answer can be cached already. The
        oldest window is asked a second time to show what a cached answer costs. One try each;
        the step stops after the second failure so that it cannot run for long."""
        patient = OpenMeteo(
            HttpClient(name="open-meteo-age", session=recorder, timeout=100.0, retries=0),
            dataclasses.replace(cfg.weather, chunk_days=400),
        )
        ends = ["2026-10-31", "2026-03-31", "2025-09-30", "2025-03-31", "2024-09-30", "2024-03-31"]
        result: dict[str, Any] = {}
        failures = 0
        for label, end in [(end, end) for end in ends] + [(f"{ends[-1]} again", ends[-1])]:
            started = time.monotonic()
            try:
                frame = patient.previous_runs(
                    13.0827, 80.2707, pd.Timestamp(end) - pd.Timedelta(days=29), pd.Timestamp(end)
                )
                result[label] = {
                    "seconds": round(time.monotonic() - started, 1),
                    "rows": int(len(frame)),
                }
            except Exception as error:  # a timeout is the very thing being looked for
                result[label] = {
                    "seconds": round(time.monotonic() - started, 1),
                    "error": f"{type(error).__name__}: {error}"[:200],
                }
                failures += 1
                if failures == 2:
                    break
        return {"window_30_days_ending": result}

    def archive_depth() -> dict[str, Any]:
        """How far back is the weather archive really filled? Ask for three days at the start of
        every month and report, for forecasts made 1, 2 and 3 days ahead, the share missing."""
        by_month = {}
        for first in pd.date_range(cfg.start, today, freq="MS"):
            frame = meteo.previous_runs(city.lat, city.lon, first, first + pd.Timedelta(days=2))
            by_month[first.strftime("%Y-%m")] = [
                round(float(frame.filter(like=f"__d{age}").isna().to_numpy().mean()), 2)
                if len(frame)
                else None
                for age in (1, 2, 3)
            ]
        return {"asked_from": str(cfg.start.date()), "missing_share_by_month": by_month}

    def forecast() -> dict[str, Any]:
        return _describe_frame(meteo.forecast(city.lat, city.lon, days=3))

    def cams_history() -> dict[str, Any]:
        return _describe_frame(meteo.cams(city.lat, city.lon, past_days=92, forecast_days=1))

    def cams_forecast() -> dict[str, Any]:
        return _describe_frame(meteo.cams(city.lat, city.lon, past_days=0, forecast_days=3))

    step("openaq_stations", find_stations)
    step("openaq_sensor_census", census)
    step("openaq_active_stations", active_stations)
    step("openaq_hours_variants", hours_variants)
    step("openaq_recent_hours", recent_hours)
    step("openaq_long_window", long_window)
    step("meteo_previous_runs", previous_runs)
    step("meteo_previous_runs_past_days", previous_runs_past_days)
    step("meteo_chunk_timing", chunk_timing)
    step("meteo_age_timing", age_timing)
    step("meteo_archive_depth", archive_depth)
    step("meteo_forecast", forecast)
    step("cams_history", cams_history)
    step("cams_forecast", cams_forecast)

    report = {
        "city": city.id,
        "generated_at": now.strftime(HOUR_FORMAT),
        "all_ok": all(s["ok"] for s in steps.values()),
        "steps": steps,
        "tables": tables,
        "requests": recorder.records,
    }
    atomic_write_text(
        out / "report.json", json.dumps(report, indent=2, ensure_ascii=False, default=str)
    )
    atomic_write_text(out / "SUMMARY.md", summary_text(report))
    return report


def summary_text(report: dict[str, Any]) -> str:
    lines = [
        f"# Probe of the real services for {report['city']} ({report['generated_at']} IST)",
        "",
    ]
    for name, step in report["steps"].items():
        mark = "OK  " if step["ok"] else "FAIL"
        detail = step.get("error") or json.dumps(
            {k: v for k, v in step.items() if k not in ("ok", "requests", "traceback")},
            ensure_ascii=False,
            default=str,
        )
        lines.append(f"- {mark} {name}: {detail[:4000]}")
    for title, rows in report.get("tables", {}).items():
        lines += ["", f"## {title}", "", "```", *rows, "```"]
    lines += ["", "## Requests", ""]
    for record in report["requests"]:
        shown = {k: v for k, v in record["params"].items() if k != "hourly"}
        lines.append(
            f"{record['n']:>2}. {record['status']} {record['url']} {shown} "
            f"({record['bytes']} bytes, {record['seconds']} s) {record['headers']}"
        )
    return "\n".join(lines) + "\n"
