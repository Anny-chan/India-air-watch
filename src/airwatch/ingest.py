"""Downloading data: stations and hourly PM2.5 from OpenAQ, forecasts and CAMS from Open-Meteo.

Every download is incremental and safe to repeat:

* the position reached for each sensor is saved (``data/state.json``), so a run that stops early,
  because the request budget or the provider's rate limit is used up, simply continues next time;
* each run re-reads the last few days, because stations report and correct values late; stored
  readings are replaced by the newer ones, never duplicated.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import pandas as pd

from .config import City, Config
from .http import ApiError, AuthError, BudgetExhausted, NotFoundError
from .openaq import OpenAQ, Station, stations_to_frame
from .openmeteo import OpenMeteo, day_chunks
from .qc import daily_mean_of
from .store import Store
from .timeutil import HOUR_FORMAT, as_ns, day
from .weather import daily_weather_features, split_vintages

log = logging.getLogger(__name__)

_DAY = pd.Timedelta(days=1)


@dataclass
class CityIngest:
    city: str
    sensors: int = 0
    rows: int = 0
    failed_sensors: list[int] = field(default_factory=list)
    stopped_early: bool = False
    message: str = ""


def plan_windows(
    start: pd.Timestamp, end: pd.Timestamp, chunk_days: int
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Consecutive [start, stop) windows no longer than ``chunk_days`` that cover start..end."""
    windows = []
    cursor = start
    while cursor < end:
        stop = min(cursor + pd.Timedelta(days=chunk_days), end)
        windows.append((cursor, stop))
        cursor = stop
    return windows


# -- OpenAQ -----------------------------------------------------------------------------------


def refresh_stations(
    cfg: Config, openaq: OpenAQ, store: Store, now: pd.Timestamp, *, force: bool = False
) -> pd.DataFrame:
    """Look up the PM2.5 stations around each city (at most once per ``stations_refresh_days``)."""
    state = store.load_state()
    known = store.load_stations()
    refreshed = state.get("stations_refreshed")
    age_days = (now - pd.Timestamp(refreshed)).days if refreshed else None
    complete = set(known["city"].astype(str)) >= {c.id for c in cfg.cities}
    if (
        not force
        and complete
        and age_days is not None
        and age_days < cfg.openaq.stations_refresh_days
    ):
        return known

    parts: list[pd.DataFrame] = []
    all_listed = True
    for city in cfg.cities:
        try:
            stations: list[Station] = openaq.discover(city, active_since=cfg.start)
        except AuthError:
            raise
        except ApiError as error:
            log.error("could not list stations for %s: %s (keeping the old list)", city.id, error)
            all_listed = False
            parts.append(known[known["city"].astype(str) == city.id])
            continue
        if not stations:
            log.warning("no PM2.5 stations found within %d m of %s", city.radius_m, city.name)
        parts.append(stations_to_frame(stations))
    parts = [p for p in parts if len(p)]  # concatenating empty frames is deprecated in pandas
    frame = pd.concat(parts, ignore_index=True) if parts else stations_to_frame([])
    for column in ("first_hour", "last_hour"):
        frame[column] = as_ns(pd.to_datetime(frame[column]))
    store.save_stations(frame)
    if all_listed:  # otherwise the next run tries again instead of waiting another week
        state["stations_refreshed"] = now.strftime(HOUR_FORMAT)
        store.save_state(state)
    return frame


def sensor_window(
    station: pd.Series, cfg: Config, state: dict, now: pd.Timestamp
) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """The time range still to download for one sensor, or None if there is nothing to ask for."""
    end = as_ns(now.floor("h"))  # hours before this one are complete
    start = cfg.start
    first = station.get("first_hour")
    if pd.notna(first):
        start = max(start, as_ns(pd.Timestamp(first).normalize()))
    fetched = state.get("openaq", {}).get(str(int(station["sensor_id"])), {}).get("fetched_to")
    if fetched:
        start = max(
            start, as_ns(pd.Timestamp(fetched)) - pd.Timedelta(hours=cfg.openaq.overlap_hours)
        )
    else:
        # Never downloaded. A sensor that stopped before the history window has nothing to give.
        # (A sensor already downloaded is always asked again: the station table is only
        # refreshed weekly, so its "last reading" can be old without the sensor being silent.)
        last = station.get("last_hour")
        if pd.notna(last) and pd.Timestamp(last) < start:
            return None
    if start >= end:
        return None
    return start, end


def ingest_city(
    cfg: Config, city: City, openaq: OpenAQ, store: Store, stations: pd.DataFrame, now: pd.Timestamp
) -> CityIngest:
    """Download new hourly readings for every PM2.5 sensor of one city."""
    summary = CityIngest(city=city.id)
    mine = stations[stations["city"].astype(str) == city.id]
    state = store.load_state()
    for _, station in mine.iterrows():
        window = sensor_window(station, cfg, state, now)
        if window is None:
            continue
        sensor_id = int(station["sensor_id"])
        summary.sensors += 1
        rows_before = summary.rows
        try:
            for chunk_start, chunk_stop in plan_windows(*window, cfg.openaq.chunk_days):
                hours = openaq.hours(sensor_id, chunk_start, chunk_stop)
                if len(hours):
                    store.append_raw(city.id, hours.assign(sensor_id=sensor_id))
                    summary.rows += len(hours)
                state.setdefault("openaq", {})[str(sensor_id)] = {
                    "fetched_to": chunk_stop.strftime(HOUR_FORMAT)
                }
                store.save_state(state)
            log.info(
                "%s: sensor %s done, %d readings (%d sensors so far)",
                city.id,
                sensor_id,
                summary.rows - rows_before,
                summary.sensors,
            )
        except BudgetExhausted as error:
            summary.stopped_early = True
            summary.message = str(error)
            log.warning("%s: stopping early, %s; the next run continues from here", city.id, error)
            return summary
        except AuthError:
            raise
        except NotFoundError as error:
            log.warning("sensor %s of %s no longer exists: %s", sensor_id, city.id, error)
            summary.failed_sensors.append(sensor_id)
        except ApiError as error:
            log.error("sensor %s of %s failed: %s", sensor_id, city.id, error)
            summary.failed_sensors.append(sensor_id)
    return summary


# -- Open-Meteo -------------------------------------------------------------------------------


def sync_weather(cfg: Config, meteo: OpenMeteo, store: Store, city: City, now: pd.Timestamp) -> int:
    """Download the weather forecasts that were made in the past for the days not yet stored.

    The work is done in windows of ``weather.chunk_days`` days and every window is saved as soon
    as it arrives, with the position kept in the state file. If the provider times out or limits
    the requests half-way, the windows already done are kept and the next run carries on from
    there. The archive of the last three days is rewritten each time in case the newest values
    were still being completed. Returns the number of days stored by this call.
    """
    state = store.load_state()
    fetched = state.get("weather", {}).get(city.id)
    start = cfg.start
    if cfg.weather.history_start:
        start = max(start, day(cfg.weather.history_start))
    if fetched:
        start = max(start, day(fetched) - pd.Timedelta(days=3))
    stored = 0
    for chunk_start, chunk_end in day_chunks(start, day(now), cfg.weather.chunk_days):
        began = time.monotonic()
        hourly = meteo.previous_runs(city.lat, city.lon, chunk_start, chunk_end)
        if not hourly.empty:
            vintages = split_vintages(hourly, cfg.weather.previous_days)
            daily = {n: daily_weather_features(v) for n, v in vintages.items()}
            store.save_weather(city.id, daily)
            stored += int(len(next(iter(daily.values()), [])))
        state.setdefault("weather", {})[city.id] = chunk_end.strftime("%Y-%m-%d")
        store.save_state(state)
        log.info(
            "%s: weather %s to %s saved (%.0f s)",
            city.id,
            chunk_start.date(),
            chunk_end.date(),
            time.monotonic() - began,
        )
    return stored


def sync_cams(
    meteo: OpenMeteo, store: Store, city: City, now: pd.Timestamp, past_days: int = 92
) -> int:
    """Keep a daily history of the CAMS model's PM2.5 at the city's location.

    Only complete days before today are stored; the day in progress is left out.
    """
    hourly = meteo.cams(city.lat, city.lon, past_days=past_days, forecast_days=1)
    daily = daily_mean_of(hourly, min_hours=6)
    daily = daily[daily.index < day(now)]
    store.save_cams(city.id, daily)
    return int(daily.notna().sum())
