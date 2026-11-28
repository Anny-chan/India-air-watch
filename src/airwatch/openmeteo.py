"""Open-Meteo clients: weather forecasts (live and past) and CAMS air quality.

Open-Meteo needs no key and is free for non-commercial use with attribution
(https://open-meteo.com/en/license). Three services are used:

* Previous Runs API: for each hour, what the weather model predicted 24, 48, 72 ... hours before
  it (``temperature_2m_previous_day1`` is the forecast made 24 hours ahead). This is what lets the
  training data contain only forecasts that really existed at the time of the prediction.
* Forecast API: the latest weather forecast, used when a live forecast is issued.
* Air Quality API: CAMS (Copernicus) global model PM2.5 on a ~45 km grid, used as a competitor.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Any

import pandas as pd

from .config import WeatherConfig
from .http import ApiError, HttpClient
from .timeutil import as_ns, day

log = logging.getLogger(__name__)

TIMEZONE = "Asia/Kolkata"
TIME_FORMAT = "%Y-%m-%dT%H:%M"
# How Open-Meteo words a refused date: "Parameter 'start_date' is out of allowed range from
# 2024-01-01 to 2026-12-04".
ALLOWED_RANGE = re.compile(r"allowed range from (\d{4}-\d{2}-\d{2}) to (\d{4}-\d{2}-\d{2})")


class OpenMeteo:
    def __init__(self, http: HttpClient, config: WeatherConfig) -> None:
        self.http = http
        self.config = config

    def previous_runs(
        self, lat: float, lon: float, start: pd.Timestamp, end: pd.Timestamp
    ) -> pd.DataFrame:
        """Hourly forecasts made N days ahead, for the days start..end (inclusive).

        Columns are named ``<variable>__d<N>``, for example ``temperature_2m__d1``.
        """
        variables = list(self.config.variables)
        names = {
            f"{v}_previous_day{n}": f"{v}__d{n}"
            for v in variables
            for n in self.config.previous_days
        }
        frames = []
        for chunk_start, chunk_end in day_chunks(day(start), day(end), self.config.chunk_days):
            payload = self._previous_runs_chunk(lat, lon, names, chunk_start, chunk_end)
            if payload is not None:
                frames.append(_hourly_frame(payload, names, "previous runs"))
        return _join(frames)

    def _previous_runs_chunk(
        self, lat: float, lon: float, names: dict[str, str], start: pd.Timestamp, end: pd.Timestamp
    ) -> Any:
        """One request. If the archive does not reach back as far as ``start`` (it says so in its
        error), ask again for the part it does hold; None when it holds none of it."""
        for attempt in (1, 2):
            params = {
                **_place(lat, lon),
                "hourly": ",".join(names),
                "start_date": start.strftime("%Y-%m-%d"),
                "end_date": end.strftime("%Y-%m-%d"),
                "timezone": TIMEZONE,
            }
            try:
                return self.http.get_json(self.config.previous_runs_url, params)
            except ApiError as error:
                allowed = ALLOWED_RANGE.search(str(error))
                if attempt == 2 or allowed is None:
                    raise
                first, last = (pd.Timestamp(text) for text in allowed.groups())
                log.warning(
                    "open-meteo previous runs: the archive covers %s to %s, not %s to %s",
                    first.date(), last.date(), start.date(), end.date(),
                )  # fmt: skip
                start, end = max(start, first), min(end, last)
                if start > end:
                    return None
        return None

    def forecast(self, lat: float, lon: float, days: int = 3) -> pd.DataFrame:
        """The latest forecast for today and the following days; columns are the variable names."""
        variables = list(self.config.variables)
        params = {
            **_place(lat, lon),
            "hourly": ",".join(variables),
            "forecast_days": days,
            "timezone": TIMEZONE,
        }
        payload = self.http.get_json(self.config.base_url, params)
        return _hourly_frame(payload, {v: v for v in variables}, "forecast")

    def cams(self, lat: float, lon: float, past_days: int, forecast_days: int) -> pd.Series:
        """CAMS PM2.5 (µg/m³), hourly, from ``past_days`` ago to ``forecast_days`` ahead."""
        params = {
            **_place(lat, lon),
            "hourly": "pm2_5",
            "past_days": past_days,
            "forecast_days": forecast_days,
            "timezone": TIMEZONE,
        }
        payload = self.http.get_json(self.config.air_quality_url, params)
        return _hourly_frame(payload, {"pm2_5": "pm25"}, "air quality")["pm25"]


def _place(lat: float, lon: float) -> dict[str, str]:
    return {"latitude": f"{lat:.4f}", "longitude": f"{lon:.4f}"}


def day_chunks(
    start: pd.Timestamp, end: pd.Timestamp, days: int
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Consecutive windows of at most ``days`` days (both ends included) covering start..end."""
    chunks = []
    cursor = start
    while cursor <= end:
        stop = min(cursor + pd.Timedelta(days=days - 1), end)
        chunks.append((cursor, stop))
        cursor = stop + pd.Timedelta(days=1)
    return chunks


def _hourly_frame(payload: Any, names: dict[str, str], what: str) -> pd.DataFrame:
    """Turn an Open-Meteo answer into a frame indexed by IST hour with the renamed columns."""
    if not isinstance(payload, dict) or "hourly" not in payload:
        reason = payload.get("reason") if isinstance(payload, dict) else payload
        raise ApiError(f"open-meteo {what}: no hourly data in the answer ({reason})")
    hourly = payload["hourly"]
    times = hourly.get("time")
    if not times:
        raise ApiError(f"open-meteo {what}: the answer has no time axis")
    index = as_ns(pd.DatetimeIndex(pd.to_datetime(times, format=TIME_FORMAT), name="hour"))
    columns: dict[str, pd.Series] = {}
    for api_name, column in names.items():
        values = hourly.get(api_name)
        if values is None:
            log.warning("open-meteo %s: '%s' is missing from the answer", what, api_name)
            values = [None] * len(index)
        if len(values) != len(index):
            raise ApiError(
                f"open-meteo {what}: '{api_name}' has {len(values)} values, expected {len(index)}"
            )
        columns[column] = pd.Series(values, index=index, dtype="float64")
    return pd.DataFrame(columns, index=index)


def _join(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame()
    joined = pd.concat(frames)
    return joined[~joined.index.duplicated(keep="last")].sort_index()
