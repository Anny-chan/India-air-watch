"""Stand-ins for the data providers, fed from synthetic worlds. No network, no waiting."""

from __future__ import annotations

import json

import pandas as pd

from airwatch.http import ApiError, AuthError
from airwatch.openaq import Station
from airwatch.timeutil import as_ns, day
from tests.synthetic import World

DAY = pd.Timedelta(days=1)


class FakeOpenAQ:
    """Serves hourly readings for ``sensors`` sensors per city, up to the time ``until``."""

    def __init__(self, worlds: dict[str, World], until, sensors: int = 6):
        self.worlds = worlds
        self.until = as_ns(pd.Timestamp(until).floor("h"))
        self.sensors = sensors
        self.fail_cities: set[str] = set()
        self.reject_key = False
        self.hour_calls = 0
        self._owner: dict[int, tuple[str, int]] = {}
        for i, city_id in enumerate(worlds):
            for k in range(sensors):
                self._owner[1000 * (i + 1) + k] = (city_id, k)

    def discover(self, city, active_since=None):
        if self.reject_key:
            raise AuthError("openaq: HTTP 401, the API key was refused")
        return [
            Station(
                city.id, sid // 10, sid, f"{city.name} {k}", city.lat, city.lon, "CPCB", None, None
            )
            for sid, (city_id, k) in self._owner.items()
            if city_id == city.id
        ]

    def hours(self, sensor_id, start, end):
        if self.reject_key:
            raise AuthError("openaq: HTTP 401, the API key was refused")
        self.hour_calls += 1
        city_id, k = self._owner[sensor_id]
        if city_id in self.fail_cities:
            raise ApiError("openaq: HTTP 500 after 5 tries")
        series = self.worlds[city_id].hourly_pm["pm25"]
        part = series[(series.index >= start) & (series.index < min(end, self.until))]
        return pd.DataFrame({"hour": part.index, "value": (part * (1 + 0.04 * (k - 1))).to_numpy()})


class FakeMeteo:
    """Previous-runs archive, the live forecast and a CAMS series that runs far too low."""

    def __init__(self, worlds: dict[str, World], cities, now):
        self.worlds = worlds
        self.by_lat = {round(c.lat, 2): c.id for c in cities}
        self.now = as_ns(pd.Timestamp(now))
        self.fail_forecast = False
        self.fail_previous_runs = False
        self.fail_cams = False

    def _world(self, lat) -> World:
        return self.worlds[self.by_lat[round(lat, 2)]]

    def previous_runs(self, lat, lon, start, end):
        if self.fail_previous_runs:
            raise ApiError("open-meteo previous runs: HTTP 500")
        frame = self._world(lat).previous_runs()
        return frame[(frame.index >= start) & (frame.index < end + DAY)]

    def forecast(self, lat, lon, days=3):
        if self.fail_forecast:
            raise ApiError("open-meteo forecast: HTTP 500")
        frame = self._world(lat).hourly_weather[1]
        today = day(self.now)
        return frame[(frame.index >= today) & (frame.index < today + days * DAY)]

    def cams(self, lat, lon, past_days, forecast_days):
        if self.fail_cams:
            raise ApiError("open-meteo air quality: HTTP 500")
        series = self._world(lat).hourly_pm["pm25"] * 0.4
        series = series[series.index.hour % 3 == 0]
        today = day(self.now)
        window = series[
            (series.index >= today - past_days * DAY) & (series.index < today + forecast_days * DAY)
        ]
        return window.rename("pm25")


class StubLLM:
    """A model that writes a faithful English notice and ignores the language it is asked for."""

    model = "stub-model"

    def __init__(self):
        self.calls = 0

    def complete(self, system, user, max_tokens=600):
        self.calls += 1
        facts = json.loads(user)
        d = facts["days"]
        low, high = d[0]["likely_range"]
        return (
            f"{facts['city']}: PM2.5 around {d[0]['expected_pm25_ug_m3']} today "
            f"(likely {low}-{high}), {d[1]['expected_pm25_ug_m3']} tomorrow and "
            f"{d[2]['expected_pm25_ug_m3']} on {d[2]['date']}; levels are {facts['trend']}."
        )
