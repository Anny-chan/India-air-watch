"""OpenAQ v3 client: which PM2.5 stations exist around a city, and their hourly values.

OpenAQ republishes the readings of government monitoring stations (for India mostly CPCB and
the state pollution control boards). The API needs a free key, sent in the ``X-API-Key`` header.
Reference: https://docs.openaq.org
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Any

import pandas as pd

from .config import City
from .http import ApiError, AuthError, BudgetExhausted, HttpClient, NotFoundError
from .timeutil import as_ns, ist_to_utc_text, utc_text_to_ist_hour

log = logging.getLogger(__name__)

PAGE_SIZE = 1000
MAX_PAGES = 20
# The date filter is applied by the server; if it were silently ignored we would store the wrong
# hours. Rows this far outside the requested window mean exactly that.
RANGE_TOLERANCE = pd.Timedelta(hours=2)
PM25 = "pm25"


@dataclass(frozen=True)
class Station:
    city: str
    location_id: int
    sensor_id: int
    name: str
    lat: float | None
    lon: float | None
    provider: str
    first_hour: pd.Timestamp | None
    last_hour: pd.Timestamp | None


STATION_COLUMNS = [
    "city", "location_id", "sensor_id", "name", "lat", "lon", "provider", "first_hour", "last_hour",
]  # fmt: skip


def stations_to_frame(stations: list[Station]) -> pd.DataFrame:
    frame = pd.DataFrame([vars(s) for s in stations], columns=STATION_COLUMNS)
    for column in ("first_hour", "last_hour"):
        frame[column] = as_ns(pd.to_datetime(frame[column]))
    return frame


class OpenAQ:
    def __init__(self, http: HttpClient, base_url: str, *, monitor_only: bool = True) -> None:
        self.http = http
        self.base_url = base_url.rstrip("/")
        self.monitor_only = monitor_only

    # -- which stations are there ------------------------------------------------------------

    def discover(self, city: City, *, active_since: pd.Timestamp | None = None) -> list[Station]:
        """The fixed (not mobile) stations with a PM2.5 sensor within the city's radius.

        A location lists its sensors but dates only the location as a whole, and one reporting
        sensor makes the whole location look alive. OpenAQ also keeps a station's old and new
        sensors side by side (Kolkata's CPCB stations have one sensor that ends in 2022 and a
        newer one from 2025). With ``active_since`` each remaining PM2.5 sensor is therefore asked
        for its own first and last reading, and sensors that stopped before that time are dropped.
        """
        params: dict[str, Any] = {
            "coordinates": f"{city.lat:.4f},{city.lon:.4f}",
            "radius": city.radius_m,
            "mobile": "false",
            "limit": PAGE_SIZE,
        }
        if self.monitor_only:
            params["monitor"] = "true"
        stations: list[Station] = []
        for page in range(1, MAX_PAGES + 1):
            payload = self._get("locations", {**params, "page": page})
            results = payload.get("results") or []
            for location in results:
                stations.extend(_stations_of(location, city.id))
            if len(results) < PAGE_SIZE:
                break
        unique = {s.sensor_id: s for s in stations}
        found = sorted(unique.values(), key=lambda s: s.sensor_id)
        if active_since is None:
            return found
        return self._reporting_since(found, active_since)

    def _reporting_since(self, stations: list[Station], since: pd.Timestamp) -> list[Station]:
        """Give each sensor its own first and last hour; keep those that reported since then."""
        kept: list[Station] = []
        for station in stations:
            # A sensor cannot have reported later than its location did: no need to ask.
            if station.last_hour is not None and station.last_hour < since:
                continue
            try:
                payload = self._get(f"sensors/{station.sensor_id}", {})
            except NotFoundError:
                continue
            except AuthError:
                raise
            except BudgetExhausted:
                raise
            except ApiError as error:
                # Keep the station with its location's dates rather than lose it to a hiccup.
                log.warning("sensor %s: could not read its dates (%s)", station.sensor_id, error)
                kept.append(station)
                continue
            found = payload.get("results") or []
            item = found[0] if found and isinstance(found[0], dict) else {}
            last = _hour_or_none(item.get("datetimeLast"))
            if last is None or last < since:
                continue
            first = _hour_or_none(item.get("datetimeFirst")) or station.first_hour
            kept.append(replace(station, first_hour=first, last_hour=last))
        return kept

    # -- hourly values -----------------------------------------------------------------------

    def hours(self, sensor_id: int, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Hourly PM2.5 of one sensor between two IST times, as a frame (hour, value)."""
        window = {"datetime_from": ist_to_utc_text(start), "datetime_to": ist_to_utc_text(end)}
        results: list[dict[str, Any]] = []
        for page in range(1, MAX_PAGES + 1):
            payload = self._get(
                f"sensors/{sensor_id}/hours", {**window, "limit": PAGE_SIZE, "page": page}
            )
            batch = payload.get("results") or []
            results.extend(batch)
            if len(batch) < PAGE_SIZE:
                break
        return _hours_frame(results, sensor_id, start, end)

    def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        payload = self.http.get_json(f"{self.base_url}/{path}", params)
        if not isinstance(payload, dict):
            raise ApiError(f"openaq: unexpected answer for {path}: {type(payload).__name__}")
        return payload


def _hour_or_none(block: Any) -> pd.Timestamp | None:
    text = (block or {}).get("utc") if isinstance(block, dict) else None
    if not text:
        return None
    try:
        return utc_text_to_ist_hour(text)
    except (ValueError, TypeError):
        return None


def _stations_of(location: dict[str, Any], city_id: str) -> list[Station]:
    if location.get("isMobile"):
        return []
    coordinates = location.get("coordinates") or {}
    provider = (location.get("provider") or {}).get("name") or ""
    found = []
    for sensor in location.get("sensors") or []:
        if (sensor.get("parameter") or {}).get("name") != PM25:
            continue
        found.append(
            Station(
                city=city_id,
                location_id=int(location["id"]),
                sensor_id=int(sensor["id"]),
                name=str(location.get("name") or sensor.get("name") or ""),
                lat=coordinates.get("latitude"),
                lon=coordinates.get("longitude"),
                provider=str(provider),
                first_hour=_hour_or_none(location.get("datetimeFirst")),
                last_hour=_hour_or_none(location.get("datetimeLast")),
            )
        )
    return found


def _hours_frame(
    results: list[dict[str, Any]], sensor_id: int, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    hours: list[pd.Timestamp] = []
    values: list[float] = []
    for item in results:
        parameter = (item.get("parameter") or {}).get("name")
        if parameter is not None and parameter != PM25:
            raise ApiError(f"openaq: sensor {sensor_id} returned '{parameter}', expected '{PM25}'")
        value = item.get("value")
        stamp = _hour_or_none((item.get("period") or {}).get("datetimeFrom"))
        if value is None or stamp is None:
            continue
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            continue
        hours.append(stamp)

    frame = pd.DataFrame(
        {"hour": pd.to_datetime(hours), "value": pd.Series(values, dtype="float64")}
    )
    frame["hour"] = as_ns(frame["hour"])
    if len(frame):
        low, high = frame["hour"].min(), frame["hour"].max()
        if low < start - RANGE_TOLERANCE or high > end + RANGE_TOLERANCE:
            raise ApiError(
                f"openaq: sensor {sensor_id} returned hours {low} to {high} for the window "
                f"{start} to {end}; the date filter was ignored, refusing to store it"
            )
    return frame.drop_duplicates("hour", keep="last").sort_values("hour").reset_index(drop=True)
