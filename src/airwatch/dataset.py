"""From stored station readings to the daily series and the per-lead tables the models use."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import qc
from .config import City, Config
from .features import build_table, vintage_for_lead
from .store import Store
from .timeutil import as_ns


@dataclass
class CityData:
    """Everything known about one city's PM2.5, after quality control."""

    city: City
    hourly: pd.DataFrame  # index hour; columns pm25 (city median), n_stations
    daily: pd.DataFrame  # index date; columns pm25 (daily mean, NaN if too few hours), n_hours
    counts: qc.QCCounts
    sensors: int

    @property
    def last_day(self) -> pd.Timestamp | None:
        """The latest day that has a usable daily mean, or None if there is none."""
        valid = self.daily["pm25"].dropna()
        return pd.Timestamp(valid.index.max()) if len(valid) else None


def build_city_data(cfg: Config, city: City, raw: pd.DataFrame) -> CityData:
    """Clean the stored (hour, sensor_id, value) readings and combine the stations."""
    clean, counts = qc.clean_readings(raw, cfg.qc)
    hourly = qc.city_hourly(clean, city.min_stations)
    daily = qc.daily_from_hourly(hourly, cfg.qc.min_hours_per_day)
    return CityData(city, hourly, daily, counts, sensors=int(raw["sensor_id"].nunique()))


def load_city(cfg: Config, store: Store, city: City) -> CityData:
    return build_city_data(cfg, city, store.load_raw(city.id))


def lead_table(
    cfg: Config,
    data: CityData,
    weather: dict[int, pd.DataFrame],
    lead: int,
    *,
    through: pd.Timestamp | None = None,
    before: pd.Timestamp | None = None,
) -> pd.DataFrame | None:
    """The training/prediction table for one city and lead, or None if there is no PM2.5 yet.

    ``before`` hides every reading from that day on (used when issuing a live forecast, so that
    nothing from the issue day itself can reach a feature, even by mistake).
    """
    daily, hourly = data.daily["pm25"], data.hourly["pm25"]
    if before is not None:
        cut = as_ns(pd.Timestamp(before))
        daily, hourly = daily[daily.index < cut], hourly[hourly.index < cut]
    if daily.dropna().empty:
        return None
    return build_table(
        daily,
        hourly,
        weather.get(vintage_for_lead(lead)),
        lead,
        cfg.diwali_days,
        through=through,
    )
