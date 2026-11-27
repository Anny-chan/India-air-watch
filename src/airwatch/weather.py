"""Turn hourly weather forecasts into the handful of numbers per day that the model uses."""

from __future__ import annotations

import numpy as np
import pandas as pd

WX_FEATURES = [
    "t2m_mean",
    "t2m_range",
    "rh_mean",
    "precip_sum",
    "wind_mean",
    "wind_u",
    "wind_v",
    "pres_mean",
    "cloud_mean",
]
MIN_WEATHER_HOURS = 18


def split_vintages(
    hourly: pd.DataFrame, days: tuple[int, ...] | list[int]
) -> dict[int, pd.DataFrame]:
    """``temperature_2m__d1`` ... -> {1: frame with a ``temperature_2m`` column, ...}."""
    vintages = {}
    for n in days:
        suffix = f"__d{n}"
        columns = {c: c[: -len(suffix)] for c in hourly.columns if c.endswith(suffix)}
        vintages[n] = hourly[list(columns)].rename(columns=columns)
    return vintages


def daily_weather_features(
    hourly: pd.DataFrame, min_hours: int = MIN_WEATHER_HOURS
) -> pd.DataFrame:
    """One row per calendar day of one forecast: means, ranges and the average wind vector.

    A summary needs at least ``min_hours`` hours of that variable, otherwise it is missing (NaN)
    and the model treats it as unknown.
    """
    if hourly.empty:
        return pd.DataFrame(columns=WX_FEATURES, dtype="float64")
    days = hourly.index.normalize()

    def daily(series: pd.Series, how: str) -> pd.Series:
        grouped = series.groupby(days)
        result = getattr(grouped, how)()
        return result.where(grouped.count() >= min_hours)

    out = pd.DataFrame(
        index=days.unique().sort_values().rename("date"), columns=WX_FEATURES, dtype="float64"
    )
    if "temperature_2m" in hourly:
        t = hourly["temperature_2m"]
        out["t2m_mean"] = daily(t, "mean")
        out["t2m_range"] = daily(t, "max") - daily(t, "min")
    if "relative_humidity_2m" in hourly:
        out["rh_mean"] = daily(hourly["relative_humidity_2m"], "mean")
    if "precipitation" in hourly:
        out["precip_sum"] = daily(hourly["precipitation"], "sum")
    if "surface_pressure" in hourly:
        out["pres_mean"] = daily(hourly["surface_pressure"], "mean")
    if "cloud_cover" in hourly:
        out["cloud_mean"] = daily(hourly["cloud_cover"], "mean")
    if "wind_speed_10m" in hourly:
        out["wind_mean"] = daily(hourly["wind_speed_10m"], "mean")
        if "wind_direction_10m" in hourly:
            # Meteorological convention: the direction is where the wind comes FROM.
            radians = np.deg2rad(hourly["wind_direction_10m"])
            speed = hourly["wind_speed_10m"]
            out["wind_u"] = daily(-speed * np.sin(radians), "mean")
            out["wind_v"] = daily(-speed * np.cos(radians), "mean")
    return out
