"""The daily run, in the order things must happen:

1. download new PM2.5 readings, weather archives and CAMS values (a failure of one city or one
   provider is recorded and the rest carries on);
2. record the outcomes that are now final and score the forecasts issued earlier;
3. once a week, replay the past as a backtest (this also calibrates the forecast ranges);
4. issue today's forecasts into the ledger and write the advisories;
5. check the health of everything and write the report.

Each stage is a function of its own so the command line can run it alone.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from . import ledger, metrics, naqi
from .advisory import LANGUAGE_NAMES, Advisory, build_facts, write_advisories
from .backtest import run_backtest, summarise
from .config import Config
from .dataset import CityData, lead_table, load_city
from .forecast import calibration_history, forecast_city, live_weather_daily
from .http import ApiError, AuthError
from .ingest import ingest_city, refresh_stations, sync_cams, sync_weather
from .llm import LLMClient
from .monitor import CityRun, run_checks
from .openaq import OpenAQ
from .openmeteo import OpenMeteo
from .reports import (
    backtest_is_due,
    load_backtest_predictions,
    save_backtest,
    save_latest,
    save_status,
)
from .store import Store
from .timeutil import HOUR_FORMAT, as_ns, day

log = logging.getLogger(__name__)


class TooEarly(RuntimeError):
    """The run started before ``model.issue_after_hour``; today's data is not in yet."""


@dataclass
class DailyResult:
    issue_date: pd.Timestamp
    status: dict[str, Any]
    runs: dict[str, CityRun]
    forecasts_added: int = 0
    outcomes_added: int = 0
    backtest_ran: bool = False
    errors: list[str] = field(default_factory=list)


# -- 1. download ------------------------------------------------------------------------------


def download(
    cfg: Config,
    store: Store,
    openaq: OpenAQ,
    meteo: OpenMeteo,
    now: pd.Timestamp,
    runs: dict[str, CityRun],
    errors: list[str],
    *,
    only_cities: set[str] | None = None,
) -> None:
    refused = "OpenAQ refused the API key; check the OPENAQ_API_KEY secret"
    try:
        stations = refresh_stations(cfg, openaq, store, now)
    except AuthError:
        errors.append(refused)
        stations = None
    for city in cfg.cities:
        if only_cities and city.id not in only_cities:
            continue
        run = runs[city.id]
        if stations is None:
            run.ingest_error = refused
        else:
            try:
                result = ingest_city(cfg, city, openaq, store, stations, now)
            except AuthError:
                errors.append(refused)
                run.ingest_error = refused
                stations = None  # no point asking for the other cities
            except Exception as error:  # a bug in one city must not stop the others
                log.exception("download failed for %s", city.id)
                run.ingest_error = f"{type(error).__name__}: {error}"
            else:
                run.sensors_requested = result.sensors
                run.rows_downloaded = result.rows
                run.failed_sensors = len(result.failed_sensors)
                run.stopped_early = result.stopped_early
        try:
            sync_weather(cfg, meteo, store, city, now)
        except ApiError as error:
            run.weather_error = str(error)
            log.warning("weather archive of %s not updated: %s", city.id, error)
        try:
            sync_cams(meteo, store, city, now)
        except ApiError as error:
            run.cams_error = str(error)
            log.warning("CAMS history of %s not updated: %s", city.id, error)


# -- 2. outcomes ------------------------------------------------------------------------------


def record_outcomes(
    cfg: Config, store: Store, datas: dict[str, CityData], now: pd.Timestamp
) -> int:
    daily = {city_id: data.daily for city_id, data in datas.items()}
    return ledger.update_outcomes(store, daily, day(now), cfg.outcomes.finalize_after_days)


# -- 3. backtest ------------------------------------------------------------------------------


def run_backtests(cfg: Config, store: Store, datas: dict[str, CityData], now: pd.Timestamp) -> bool:
    """Replay the past for every city and lead; returns False if there was nothing to test yet."""
    frames, cities = [], {}
    for city in cfg.cities:
        data, weather = datas[city.id], store.load_weather(city.id)
        for lead in cfg.model.leads:
            table = lead_table(cfg, data, weather, lead)
            if table is None:
                continue
            predictions = run_backtest(table, cfg)
            if predictions.empty:
                log.info("%s lead %d: not enough history for a backtest yet", city.id, lead)
                continue
            predictions.insert(0, "city", city.id)
            predictions.insert(1, "lead", lead)
            frames.append(predictions)
            cities.setdefault(city.id, {})[str(lead)] = metrics.jsonable(
                summarise(predictions, cfg)
            )
            log.info("backtest %s lead %d: %d days", city.id, lead, len(predictions))
    if not frames:
        return False
    save_backtest(store, pd.concat(frames, ignore_index=True), cities, cfg, now)
    return True


# -- 4. forecasts and advisories --------------------------------------------------------------


def issue_forecasts(
    cfg: Config,
    store: Store,
    meteo: OpenMeteo,
    datas: dict[str, CityData],
    runs: dict[str, CityRun],
    now: pd.Timestamp,
) -> int:
    """Write today's forecasts into the ledger; returns how many new lines were added."""
    issue_date = day(now)
    backtest = load_backtest_predictions(store)
    live = ledger.scored(store)
    horizon = max(cfg.model.leads) + 1
    added = 0
    for city in cfg.cities:
        run = runs[city.id]
        try:
            live_weather = None
            try:
                live_weather = live_weather_daily(meteo.forecast(city.lat, city.lon, days=horizon))
            except ApiError as error:
                log.warning("no live weather for %s: %s", city.id, error)
            run.live_weather = live_weather is not None
            cams_hourly = None
            try:
                cams_hourly = meteo.cams(city.lat, city.lon, past_days=0, forecast_days=horizon)
            except ApiError as error:
                run.cams_error = run.cams_error or str(error)
            result = forecast_city(
                cfg,
                datas[city.id],
                store.load_weather(city.id),
                issue_date,
                now,
                live_weather=live_weather,
                cams_history=store.load_cams(city.id),
                cams_hourly=cams_hourly,
                history=calibration_history(backtest, live, city.id),
            )
            run.notes += result.notes
            run.n_train = result.n_train
            added += ledger.append_forecasts(store, result.rows)
        except Exception as error:  # one city failing must not stop the others
            log.exception("forecast failed for %s", city.id)
            run.error = f"{type(error).__name__}: {error}"
    return added


def publish_advisories(
    cfg: Config, store: Store, llm: LLMClient | None, now: pd.Timestamp
) -> dict[str, dict[str, Advisory]]:
    """Write the advisory of every city and language not yet written today; returns the new ones."""
    issue_date = day(now)
    forecasts = ledger.load_forecasts(store)
    today = forecasts[forecasts["issue_date"] == issue_date]
    existing = ledger.load_advisories(store)
    done = {
        (str(c), str(k))
        for c, k in zip(
            existing.loc[existing["issue_date"] == issue_date, "city"],
            existing.loc[existing["issue_date"] == issue_date, "lang"],
            strict=True,
        )
    }
    written: dict[str, dict[str, Advisory]] = {}
    rows = []
    for city in cfg.cities:
        mine = today[today["city"].astype(str) == city.id].sort_values("lead")
        if len(mine) < 3:
            continue
        languages = tuple(k for k in cfg.advisory.languages if (city.id, k) not in done)
        if not languages:
            continue
        facts = build_facts(city, mine.assign(lead=mine["lead"].astype(int)), issue_date)
        advisories = write_advisories(facts, languages, llm)
        written[city.id] = advisories
        for lang, advisory in advisories.items():
            if advisory.problems:
                log.warning(
                    "%s/%s: %s text not used (%s)",
                    city.id, lang, LANGUAGE_NAMES[lang], "; ".join(advisory.problems),
                )  # fmt: skip
            rows.append(
                {
                    "issue_date": issue_date,
                    "city": city.id,
                    "lang": lang,
                    "source": advisory.source,
                    "text": advisory.text,
                }
            )
    if rows:
        ledger.append_advisories(store, pd.DataFrame(rows, columns=ledger.ADVISORY_COLUMNS))
    return written


def build_latest(
    cfg: Config, store: Store, now: pd.Timestamp, runs: dict[str, CityRun] | None
) -> dict:
    """Today's forecasts and advisories, as the dashboard reads them."""
    issue_date = day(now)
    forecasts = ledger.load_forecasts(store)
    advisories = ledger.load_advisories(store)
    # When the newest of today's forecasts was saved. Running the day again later moves
    # "generated_at" but not this: the ledger keeps the first forecast, and so does this time.
    saved = forecasts.loc[forecasts["issue_date"] == issue_date, "issued_at"]
    issued_at = saved.max() if len(saved) else pd.NaT
    cities: dict[str, Any] = {}
    for city in cfg.cities:
        mine = forecasts[
            (forecasts["city"].astype(str) == city.id) & (forecasts["issue_date"] == issue_date)
        ].sort_values("lead")
        texts = advisories[
            (advisories["city"].astype(str) == city.id) & (advisories["issue_date"] == issue_date)
        ]
        cities[city.id] = {
            "name": city.name,
            "name_bn": city.local_name("bn"),
            "name_hi": city.local_name("hi"),
            "days": [
                metrics.jsonable(
                    {
                        "lead": int(row["lead"]),
                        "date": row["target_date"].strftime("%Y-%m-%d"),
                        "p10": row["p10"],
                        "p50": row["p50"],
                        "p90": row["p90"],
                        "band": int(row["band"]),
                        "band_name": naqi.BAND_NAMES[int(row["band"])],
                        "calibrated": bool(row["calibrated"]),
                        "weather_used": bool(row["weather_used"]),
                        "persistence": row["persistence"],
                        "climatology": row["climatology"],
                        "cams": row["cams_corrected"],
                    }
                )
                for _, row in mine.iterrows()
            ],
            "advisories": {
                str(r["lang"]): {"text": str(r["text"]), "source": str(r["source"])}
                for _, r in texts.iterrows()
            },
            "notes": list(runs[city.id].notes) if runs and city.id in runs else [],
        }
    return {
        "generated_at": as_ns(pd.Timestamp(now)).strftime(HOUR_FORMAT),
        "issued_at": None if pd.isna(issued_at) else issued_at.strftime(HOUR_FORMAT),
        "issue_date": issue_date.strftime("%Y-%m-%d"),
        "cities": cities,
    }


# -- the whole day ----------------------------------------------------------------------------


def run_daily(
    cfg: Config,
    store: Store,
    openaq: OpenAQ,
    meteo: OpenMeteo,
    llm: LLMClient | None,
    now: pd.Timestamp,
    *,
    force: bool = False,
    force_backtest: bool = False,
) -> DailyResult:
    now = as_ns(pd.Timestamp(now))
    if now.hour < cfg.model.issue_after_hour and not force:
        raise TooEarly(
            f"it is {now:%H:%M} IST; forecasts are issued after "
            f"{cfg.model.issue_after_hour:02d}:00 so that the morning's data is in "
            "(use --force to override)"
        )
    runs = {city.id: CityRun(city.id) for city in cfg.cities}
    errors: list[str] = []

    log.info("downloading")
    download(cfg, store, openaq, meteo, now, runs, errors)
    datas = {city.id: load_city(cfg, store, city) for city in cfg.cities}

    log.info("recording outcomes")
    outcomes_added = record_outcomes(cfg, store, datas, now)

    backtest_ran = False
    if force_backtest or backtest_is_due(store, now):
        log.info("running the backtest")
        try:
            backtest_ran = run_backtests(cfg, store, datas, now)
        except Exception as error:  # the forecasts can still be issued with raw ranges
            log.exception("the backtest failed")
            errors.append(f"backtest failed: {type(error).__name__}: {error}")

    log.info("issuing forecasts")
    added = issue_forecasts(cfg, store, meteo, datas, runs, now)
    try:
        publish_advisories(cfg, store, llm, now)
    except Exception as error:
        log.exception("advisories failed")
        errors.append(f"advisories failed: {type(error).__name__}: {error}")

    save_latest(store, build_latest(cfg, store, now, runs))
    status = run_checks(cfg, store, now, datas, runs, errors)
    save_status(store, status)
    return DailyResult(day(now), status, runs, added, outcomes_added, backtest_ran, errors)
