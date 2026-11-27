"""Is the pipeline healthy? Checks on the data, the forecasts and the model, written to
``reports/status.json`` after every run.

Each check has a level: ``ok``, ``warn`` (shown on the dashboard) or ``fail``. The daily workflow
fails when the overall level is ``fail``, so GitHub e-mails the owner instead of the project
quietly publishing nothing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from . import ledger, metrics
from .config import City, Config
from .dataset import CityData
from .forecast import MAX_STALE_DAYS
from .reports import load_backtest_summary
from .store import Store
from .timeutil import HOUR_FORMAT, as_ns, day, parse_hours

LEVELS = {"ok": 0, "warn": 1, "fail": 2}

FRESH_DAYS = 2  # yesterday (age 1) should be complete; 2 is tolerated
STATIONS_WARN_SHARE = 0.6  # fewer than 60 % of the usual number of reporting sensors
COVERAGE_WARN, COVERAGE_FAIL = 0.8, 0.5  # share of the last 7 days' hours with a city value
WEATHER_MAX_AGE_DAYS = 3
BACKTEST_MAX_AGE_DAYS = 10
DRIFT_MIN_SCORED = 14
DRIFT_RATIO = 1.5  # live error more than 1.5 x the backtest error
DIWALI_RUNWAY_DAYS = 45


@dataclass
class Check:
    scope: str  # a city id, or "all"
    name: str
    level: str
    message: str


@dataclass
class CityRun:
    """What happened to one city during the latest run (filled in by the pipeline)."""

    city: str
    sensors_requested: int = 0
    rows_downloaded: int = 0
    failed_sensors: int = 0
    stopped_early: bool = False
    ingest_error: str = ""
    weather_error: str = ""
    cams_error: str = ""
    live_weather: bool | None = None  # None: not attempted
    error: str = ""  # an unexpected failure while forecasting
    notes: list[str] = field(default_factory=list)
    n_train: dict[int, int] = field(default_factory=dict)


def run_checks(
    cfg: Config,
    store: Store,
    now: pd.Timestamp,
    datas: dict[str, CityData],
    runs: dict[str, CityRun] | None = None,
    global_errors: tuple[str, ...] | list[str] = (),
) -> dict[str, Any]:
    now = as_ns(pd.Timestamp(now))
    today = day(now)
    forecasts = ledger.load_forecasts(store)
    scored = ledger.scored(store)
    summary = load_backtest_summary(store)
    checks: list[Check] = []
    cities: dict[str, Any] = {}
    for city in cfg.cities:
        info, found = _city_checks(
            cfg,
            store,
            city,
            datas[city.id],
            (runs or {}).get(city.id),
            forecasts,
            scored,
            summary,
            now,
        )
        cities[city.id] = info
        checks += found
    checks += _global_checks(cfg, summary, today, global_errors)
    overall = max((c.level for c in checks), key=LEVELS.__getitem__, default="ok")
    return {
        "generated_at": now.strftime(HOUR_FORMAT),
        "issue_date": today.strftime("%Y-%m-%d"),
        "overall": overall,
        "cities": cities,
        "checks": [asdict(c) for c in checks],
    }


def _level(value: float, warn_at: float, fail_at: float, *, higher_is_worse: bool) -> str:
    if higher_is_worse:
        return "fail" if value >= fail_at else "warn" if value >= warn_at else "ok"
    return "fail" if value < fail_at else "warn" if value < warn_at else "ok"


def _city_checks(
    cfg: Config,
    store: Store,
    city: City,
    data: CityData,
    run: CityRun | None,
    forecasts: pd.DataFrame,
    scored: pd.DataFrame,
    summary: dict[str, Any] | None,
    now: pd.Timestamp,
) -> tuple[dict[str, Any], list[Check]]:
    today = day(now)
    checks: list[Check] = []

    def add(name: str, level: str, message: str) -> None:
        checks.append(Check(city.id, name, level, message))

    info: dict[str, Any] = {
        "qc": {
            "readings": data.counts.readings,
            "not_positive": data.counts.not_positive,
            "too_high": data.counts.too_high,
            "flatline": data.counts.flatline,
        },
        "sensors": data.sensors,
    }

    # -- newest data
    last = data.last_day
    if last is None:
        info["last_day"] = None
        add("data_freshness", "fail", "no PM2.5 readings stored yet")
    else:
        age = (today - last).days
        info["last_day"], info["age_days"] = last.strftime("%Y-%m-%d"), age
        level = "ok" if age <= FRESH_DAYS else "warn" if age <= MAX_STALE_DAYS else "fail"
        add("data_freshness", level, f"the newest complete day is {last.date()} ({age} days ago)")

    # -- sensors reporting now compared with a normal month
    raw = store.load_raw(city.id, start=today - pd.Timedelta(days=40))
    if raw.empty:
        info["sensors_recent"] = 0
        add("stations", "fail", "no sensor reported in the last 40 days")
    else:
        recent = int(raw.loc[raw["hour"] >= today - pd.Timedelta(days=3), "sensor_id"].nunique())
        per_day = raw.groupby(raw["hour"].dt.normalize())["sensor_id"].nunique()
        past = per_day[
            (per_day.index >= today - pd.Timedelta(days=33))
            & (per_day.index < today - pd.Timedelta(days=3))
        ]
        typical = float(past.median()) if len(past) >= 7 else None
        info["sensors_recent"], info["sensors_typical"] = recent, typical
        if recent < city.min_stations:
            add(
                "stations",
                "fail",
                f"{recent} sensors reported in the last 3 days; {city.min_stations} are needed",
            )
        elif typical and recent < STATIONS_WARN_SHARE * typical:
            add(
                "stations",
                "warn",
                f"{recent} sensors reported in the last 3 days, usually about {typical:.0f}",
            )
        else:
            add("stations", "ok", f"{recent} sensors reported in the last 3 days")

    # -- hours of the last week with a city value
    hours = pd.date_range(today - pd.Timedelta(days=7), today - pd.Timedelta(hours=1), freq="h")
    coverage = float(data.hourly["pm25"].reindex(hours).notna().mean()) if len(data.hourly) else 0.0
    info["coverage_7d"] = round(coverage, 3)
    add(
        "coverage",
        _level(coverage, COVERAGE_WARN, COVERAGE_FAIL, higher_is_worse=False),
        f"{coverage:.0%} of the last 7 days' hours have a city value",
    )

    # -- archived weather
    weather = store.load_weather(city.id).get(1)
    if weather is None or weather.empty:
        info["weather_last_day"] = None
        add(
            "weather_archive",
            "warn",
            "no archived weather forecasts; forecasts run without weather",
        )
    else:
        newest = pd.Timestamp(weather.index.max())
        age = (today - newest).days
        info["weather_last_day"] = newest.strftime("%Y-%m-%d")
        add(
            "weather_archive",
            "ok" if age <= WEATHER_MAX_AGE_DAYS else "warn",
            f"archived weather forecasts reach {newest.date()}",
        )

    # -- what the latest run did
    if run is not None:
        _run_checks(city, run, add)

    # -- today's forecasts
    expected = len(cfg.model.leads)
    issued = forecasts[
        (forecasts["city"].astype(str) == city.id) & (forecasts["issue_date"] == today)
    ]
    info["forecasts_today"] = int(len(issued))
    if len(issued) >= expected:
        add("forecast", "ok", f"{len(issued)} forecasts issued for {today.date()}")
    elif now.hour >= cfg.model.issue_after_hour or run is not None:
        why = (
            run.error if run and run.error else "; ".join(run.notes) if run else ""
        ) or "no reason recorded"
        add(
            "forecast",
            "fail" if len(issued) == 0 else "warn",
            f"{len(issued)} of {expected} forecasts issued for {today.date()}: {why}",
        )

    # -- is the live error in line with the backtest?
    check = _drift_check(city, scored, summary, today, cfg)
    if check is not None:
        add(*check)
    return info, checks


def _run_checks(city: City, run: CityRun, add) -> None:
    if run.ingest_error:
        add("download", "fail", f"OpenAQ download failed: {run.ingest_error}")
    elif run.stopped_early:
        add("download", "warn", "OpenAQ request budget used up; the next run continues from here")
    elif run.sensors_requested and run.failed_sensors >= run.sensors_requested:
        add("download", "fail", f"all {run.failed_sensors} sensors failed to download")
    elif run.failed_sensors:
        add(
            "download",
            "warn",
            f"{run.failed_sensors} of {run.sensors_requested} sensors failed to download",
        )
    else:
        add(
            "download",
            "ok",
            f"{run.rows_downloaded} new hourly readings from {run.sensors_requested} sensors",
        )
    if run.weather_error:
        add("weather_download", "warn", f"weather archive not updated: {run.weather_error}")
    if run.live_weather is False:
        add(
            "live_weather",
            "warn",
            "no live weather forecast; forecasts were issued without weather",
        )
    if run.cams_error:
        add("cams", "warn", f"CAMS comparison unavailable: {run.cams_error}")


def _drift_check(
    city: City,
    scored: pd.DataFrame,
    summary: dict[str, Any] | None,
    today: pd.Timestamp,
    cfg: Config,
) -> tuple[str, str, str] | None:
    if scored.empty or not summary:
        return None
    recent = scored[
        (scored["city"].astype(str) == city.id)
        & (scored["target_date"] >= today - pd.Timedelta(days=30))
    ]
    worst, text = 0.0, ""
    for lead in cfg.model.leads:
        part = recent[recent["lead"] == lead]
        reference = (
            summary.get("cities", {})
            .get(city.id, {})
            .get(str(lead), {})
            .get("models", {})
            .get("gbm", {})
            .get("mae")
        )
        if len(part) < DRIFT_MIN_SCORED or not reference:
            continue
        ratio = metrics.mae(part["y"], part["p50"]) / reference
        if ratio > worst:
            worst, text = (
                ratio,
                f"lead {lead}: live MAE {metrics.mae(part['y'], part['p50']):.1f} "
                f"vs backtest {reference:.1f}",
            )
    if not worst:
        return None
    level = "warn" if worst > DRIFT_RATIO else "ok"
    return ("model_drift", level, f"{text} ({worst:.1f}x)")


def _global_checks(
    cfg: Config, summary: dict[str, Any] | None, today: pd.Timestamp, global_errors
) -> list[Check]:
    checks = [Check("all", "pipeline", "fail", str(error)) for error in global_errors]
    if not summary or "generated_at" not in summary:
        checks.append(
            Check(
                "all",
                "backtest",
                "warn",
                "no backtest yet; forecast ranges are not calibrated and no skill is reported",
            )
        )
    else:
        generated = parse_hours(pd.Series([summary["generated_at"]])).iloc[0]
        age = (today - day(generated)).days
        checks.append(
            Check(
                "all",
                "backtest",
                "ok" if age <= BACKTEST_MAX_AGE_DAYS else "warn",
                f"the backtest was last run on {generated.date()}",
            )
        )
    last_diwali = max(cfg.diwali_days, default=None)
    if last_diwali is None or (last_diwali - today).days < DIWALI_RUNWAY_DAYS:
        checks.append(
            Check(
                "all",
                "diwali_dates",
                "warn",
                "add the next Diwali dates to config.yaml (calendar feature)",
            )
        )
    return checks
