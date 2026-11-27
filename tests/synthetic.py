"""A made-up city with known structure, for tests and for trying out the dashboard.

Nothing here resembles real measurements. It exists so that tests can check that the code *finds*
structure that really is there (wind and rain lower PM2.5, winter raises it, yesterday matters)
and does *not* find structure that is not there (the ``noise`` world).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from airwatch import qc
from airwatch.weather import daily_weather_features

VARIABLES = (
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "surface_pressure",
    "wind_speed_10m",
    "wind_direction_10m",
    "cloud_cover",
)
# Standard deviation of the forecast error one day ahead, per variable (it grows with the lead).
FORECAST_NOISE = {
    "temperature_2m": 1.0,
    "relative_humidity_2m": 4.0,
    "precipitation": 2.0,
    "surface_pressure": 1.0,
    "wind_speed_10m": 1.5,
    "wind_direction_10m": 30.0,
    "cloud_cover": 10.0,
}


@dataclass
class World:
    days: pd.DatetimeIndex
    hourly_pm: pd.DataFrame  # columns pm25, n_stations; index hour
    hourly_weather: dict[int, pd.DataFrame] = field(
        default_factory=dict
    )  # 0 = truth, N = N-day forecast
    daily_level: np.ndarray = field(default_factory=lambda: np.array([]))

    @property
    def daily(self) -> pd.Series:
        return qc.daily_from_hourly(self.hourly_pm, min_hours=18)["pm25"]

    def wx_daily(self, vintage: int) -> pd.DataFrame:
        return daily_weather_features(self.hourly_weather[vintage])

    def previous_runs(self, vintages=(1, 2, 3)) -> pd.DataFrame:
        parts = {
            f"{variable}__d{n}": self.hourly_weather[n][variable]
            for n in vintages
            for variable in VARIABLES
        }
        return pd.DataFrame(parts)


def generate(
    start: str = "2024-01-01",
    end: str = "2026-11-30",
    seed: int = 0,
    *,
    kind: str = "weather",
    diwali: tuple[str, ...] = (),
    forecast_error: float = 1.0,
) -> World:
    """Hourly PM2.5 and weather for a made-up city.

    kind="weather": PM2.5 depends on season, wind, rain and yesterday's level.
    kind="noise":   PM2.5 is independent noise around a constant (nothing to find).
    """
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, end, freq="D").astype("datetime64[ns]")
    n = len(days)
    doy = days.day_of_year.to_numpy()
    winter = np.cos(2 * np.pi * (doy - 20) / 365.25)
    monsoon = ((doy > 165) & (doy < 270)).astype(float)

    weather = {
        "temperature_2m": 27 - 7 * winter + 1.5 * rng.standard_normal(n),
        "relative_humidity_2m": np.clip(
            60 + 25 * monsoon - 6 * winter + 8 * rng.standard_normal(n), 15, 100
        ),
        "precipitation": monsoon * (rng.random(n) < 0.6) * rng.gamma(1.5, 5.0, n),
        "surface_pressure": 1005 + 4 * winter + 2 * rng.standard_normal(n),
        "wind_speed_10m": np.clip(9 - 2 * winter + 3.0 * rng.standard_normal(n), 1.0, None),
        "wind_direction_10m": rng.uniform(0, 360, n),
        "cloud_cover": np.clip(35 + 45 * monsoon + 15 * rng.standard_normal(n), 0, 100),
    }

    if kind == "weather":
        shocks = 0.2 * rng.standard_normal(n)
        ar = np.zeros(n)
        for t in range(1, n):
            ar[t] = 0.7 * ar[t - 1] + shocks[t]
        log_level = (
            4.1
            + 0.55 * winter
            - 0.05 * weather["wind_speed_10m"]
            - 0.03 * np.minimum(weather["precipitation"], 25)
            + ar
        )
        for date in diwali:
            near = np.abs((days - pd.Timestamp(date)).days) <= 1
            log_level = log_level + 0.6 * near
    else:
        log_level = 4.0 + 0.3 * rng.standard_normal(n)
    level = np.exp(log_level)

    hours = pd.date_range(days[0], periods=n * 24, freq="h").astype("datetime64[ns]")
    hod = hours.hour.to_numpy()
    diurnal = 1 + 0.35 * np.cos(2 * np.pi * (hod - 8) / 24)
    pm = np.repeat(level, 24) * diurnal * np.exp(0.08 * rng.standard_normal(n * 24))
    hourly_pm = pd.DataFrame(
        {"pm25": pm, "n_stations": 4}, index=pd.DatetimeIndex(hours, name="hour")
    )

    def hourly(scale: float) -> pd.DataFrame:
        noise = {
            v: np.repeat(scale * FORECAST_NOISE[v] * rng.standard_normal(n), 24) if scale else 0.0
            for v in VARIABLES
        }
        daily = {v: np.repeat(weather[v], 24) + noise[v] for v in VARIABLES}
        frame = pd.DataFrame(
            {
                "temperature_2m": daily["temperature_2m"] + 5 * np.sin(2 * np.pi * (hod - 9) / 24),
                "relative_humidity_2m": np.clip(
                    daily["relative_humidity_2m"] - 8 * np.sin(2 * np.pi * (hod - 9) / 24), 5, 100
                ),
                "precipitation": np.clip(daily["precipitation"], 0, None) / 24,
                "surface_pressure": daily["surface_pressure"] + 0.6 * np.sin(2 * np.pi * hod / 12),
                "wind_speed_10m": np.clip(
                    daily["wind_speed_10m"] * (1 + 0.3 * np.sin(2 * np.pi * (hod - 14) / 24)),
                    0.2,
                    None,
                ),
                "wind_direction_10m": daily["wind_direction_10m"] % 360,
                "cloud_cover": np.clip(daily["cloud_cover"], 0, 100),
            },
            index=pd.DatetimeIndex(hours, name="hour"),
        )
        return frame

    vintages = {0: hourly(0.0)}
    for lead in (1, 2, 3):
        vintages[lead] = hourly(forecast_error * 0.5 * lead)
    return World(days=days, hourly_pm=hourly_pm, hourly_weather=vintages, daily_level=level)
