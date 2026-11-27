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
from .store import atomic_write_text
from .timeutil import HOUR_FORMAT, day

log = logging.getLogger(__name__)

KEPT_HEADERS = ("content-type", "retry-after", "x-ratelimit-limit", "x-ratelimit-used")
MAX_BODY_BYTES = 300_000


class Recorder:
    """Stands in for a ``requests`` session: passes every call on and keeps the answers."""

    def __init__(self, out: Path, session: Any = None) -> None:
        self.out = out
        self.session = session or requests.Session()
        self.records: list[dict[str, Any]] = []

    def get(self, url: str, params=None, headers=None, timeout=None):
        started = time.monotonic()
        response = self.session.get(url, params=params, headers=headers, timeout=timeout)
        number = len(self.records) + 1
        body = response.text or ""
        parsed = urlparse(url)
        name = f"{number:02d}_{parsed.netloc.split('.')[0]}_{Path(parsed.path).name}.json"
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
                "file": f"raw/{name}",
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
    stations: list[Any] = []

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

    def recent_hours() -> dict[str, Any]:
        if not stations:
            raise RuntimeError("no stations were found, so there is nothing to download")
        result = {}
        for station in stations[:3]:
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
        busiest = max(stations, key=lambda s: (s.last_hour is not None, str(s.last_hour)))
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
    step("openaq_recent_hours", recent_hours)
    step("openaq_long_window", long_window)
    step("meteo_previous_runs", previous_runs)
    step("meteo_previous_runs_past_days", previous_runs_past_days)
    step("meteo_archive_depth", archive_depth)
    step("meteo_forecast", forecast)
    step("cams_history", cams_history)
    step("cams_forecast", cams_forecast)

    report = {
        "city": city.id,
        "generated_at": now.strftime(HOUR_FORMAT),
        "all_ok": all(s["ok"] for s in steps.values()),
        "steps": steps,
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
        lines.append(f"- {mark} {name}: {detail[:2500]}")
    lines += ["", "## Requests", ""]
    for record in report["requests"]:
        shown = {k: v for k, v in record["params"].items() if k != "hourly"}
        lines.append(
            f"{record['n']:>2}. {record['status']} {record['url']} {shown} "
            f"({record['bytes']} bytes, {record['seconds']} s) {record['headers']}"
        )
    return "\n".join(lines) + "\n"
