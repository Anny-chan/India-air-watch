"""Test doubles and builders shared by the tests. No test uses the network or waits."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pandas as pd
from requests.structures import CaseInsensitiveDict

from airwatch.timeutil import IST_OFFSET


class FakeResponse:
    def __init__(
        self,
        status: int = 200,
        payload: Any = None,
        headers: dict | None = None,
        text: str | None = None,
    ):
        self.status_code = status
        self._payload = payload
        self.headers = CaseInsensitiveDict(headers or {})
        self.text = text if text is not None else json.dumps(payload)

    def json(self) -> Any:
        if self._payload is None:
            raise ValueError("not JSON")
        return self._payload


class FakeSession:
    """Plays back scripted replies (a list) or asks a function, and records every request."""

    def __init__(self, replies: list[Any] | Callable[[str, dict], Any]):
        self.replies = replies
        self.calls: list[dict[str, Any]] = []

    def get(
        self,
        url: str,
        params: dict | None = None,
        headers: dict | None = None,
        timeout: float | None = None,
    ):
        self.calls.append(
            {"url": url, "params": dict(params or {}), "headers": dict(headers or {})}
        )
        reply = (
            self.replies.pop(0)
            if isinstance(self.replies, list)
            else self.replies(url, dict(params or {}))
        )
        if isinstance(reply, Exception):
            raise reply
        return reply

    def post(
        self,
        url: str,
        json: dict | None = None,
        headers: dict | None = None,
        timeout: float | None = None,
    ):
        self.calls.append(
            {"url": url, "json": json, "headers": dict(headers or {}), "method": "post"}
        )
        reply = self.replies.pop(0) if isinstance(self.replies, list) else self.replies(url, json)
        if isinstance(reply, Exception):
            raise reply
        return reply


class FakeClock:
    """A clock that only moves when something sleeps."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def utc_text(ist_hour: str) -> str:
    """'2026-11-27 09:00' (IST) -> '2026-11-27T03:30:00Z'."""
    return (pd.Timestamp(ist_hour) - IST_OFFSET).strftime("%Y-%m-%dT%H:%M:%SZ")


def openaq_hour(ist_hour: str, value: float | None, parameter: str = "pm25") -> dict[str, Any]:
    """One item of an OpenAQ ``/sensors/{id}/hours`` answer, built from the documented schema."""
    start = pd.Timestamp(ist_hour)
    end = start + pd.Timedelta(hours=1)
    return {
        "value": value,
        "flagInfo": {"hasFlags": False},
        "parameter": {"id": 2, "name": parameter, "units": "µg/m³", "displayName": "PM2.5"},
        "period": {
            "label": "1hour",
            "interval": "01:00:00",
            "datetimeFrom": {
                "utc": utc_text(ist_hour),
                "local": start.strftime("%Y-%m-%dT%H:%M:%S+05:30"),
            },
            "datetimeTo": {
                "utc": utc_text(str(end)),
                "local": end.strftime("%Y-%m-%dT%H:%M:%S+05:30"),
            },
        },
        "coordinates": None,
        "summary": None,
        "coverage": {"expectedCount": 1, "observedCount": 1, "percentComplete": 100.0},
    }


def openaq_sensor(
    sensor_id: int, first: str | None, last: str | None, parameter: str = "pm25"
) -> dict[str, Any]:
    """One item of an OpenAQ ``/sensors/{id}`` answer, in the shape the real service sent on
    2026-11-28: the sensor's own first and last reading, its coverage and its latest value."""
    return {
        "id": sensor_id,
        "name": f"{parameter} µg/m³",
        "parameter": {"id": 2, "name": parameter, "units": "µg/m³", "displayName": "PM2.5"},
        "datetimeFirst": {"utc": utc_text(first), "local": first} if first else None,
        "datetimeLast": {"utc": utc_text(last), "local": last} if last else None,
        "coverage": {
            "expectedCount": 100,
            "observedCount": 80,
            "percentComplete": 80.0,
            "percentCoverage": 20.0,
        },  # fmt: skip
        "latest": {"datetime": {"utc": utc_text(last)}, "value": 63.5} if last else None,
        "summary": {"min": 5.0, "median": 60.0, "max": 400.0, "avg": 80.0},
    }


def openaq_page(results: list[dict[str, Any]], page: int = 1, limit: int = 1000) -> dict[str, Any]:
    return {
        "meta": {
            "name": "openaq-api",
            "website": "/",
            "page": page,
            "limit": limit,
            "found": len(results),
        },
        "results": results,
    }


def openaq_location(
    location_id: int,
    name: str,
    sensors: list[tuple[int, str]],
    *,
    mobile: bool = False,
    first: str | None = "2023-05-01 00:00",
    last: str | None = "2026-11-27 08:00",
    provider: str = "CPCB",
) -> dict[str, Any]:
    return {
        "id": location_id,
        "name": name,
        "isMobile": mobile,
        "isMonitor": True,
        "provider": {"id": 1, "name": provider},
        "coordinates": {"latitude": 22.55 + location_id / 1000, "longitude": 88.35},
        "sensors": [
            {
                "id": sid,
                "name": f"{param} µg/m³",
                "parameter": {"id": 2, "name": param, "units": "µg/m³"},
            }
            for sid, param in sensors
        ],
        "datetimeFirst": {"utc": utc_text(first), "local": first} if first else None,
        "datetimeLast": {"utc": utc_text(last), "local": last} if last else None,
    }


def hourly_payload(
    start: str, hours: int, columns: dict[str, list[float | None] | float]
) -> dict[str, Any]:
    """An Open-Meteo style answer: an hourly time axis from ``start`` (IST), ``hours`` long."""
    times = [t.strftime("%Y-%m-%dT%H:%M") for t in pd.date_range(start, periods=hours, freq="h")]
    data: dict[str, Any] = {"time": times}
    for name, values in columns.items():
        data[name] = list(values) if isinstance(values, list) else [values] * hours
    return {"latitude": 22.57, "longitude": 88.36, "timezone": "Asia/Kolkata", "hourly": data}


def make_config(**overrides):
    """The shipped configuration with some settings replaced (nested dicts are merged)."""
    from pathlib import Path

    import yaml

    from airwatch.config import config_from_dict

    raw = yaml.safe_load(
        (Path(__file__).resolve().parent.parent / "config.yaml").read_text(encoding="utf-8")
    )

    def merge(target: dict, changes: dict) -> None:
        for key, value in changes.items():
            if isinstance(value, dict) and isinstance(target.get(key), dict):
                merge(target[key], value)
            else:
                target[key] = value

    merge(raw, overrides)
    return config_from_dict(raw)
