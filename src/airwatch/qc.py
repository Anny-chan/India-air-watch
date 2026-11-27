"""Quality control of station readings and their combination into one city series.

Government monitors do fail: instruments get stuck on one value, report zeros while being
serviced, or spike to impossible values. The rules here are deliberately few and simple, and
every reading they remove is counted, so the cost of the cleaning is visible.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import QCConfig
from .timeutil import as_ns


@dataclass
class QCCounts:
    """How many readings were looked at and how many each rule removed."""

    readings: int = 0
    not_positive: int = 0
    too_high: int = 0
    flatline: int = 0

    @property
    def removed(self) -> int:
        return self.not_positive + self.too_high + self.flatline

    def __add__(self, other: QCCounts) -> QCCounts:
        return QCCounts(
            self.readings + other.readings,
            self.not_positive + other.not_positive,
            self.too_high + other.too_high,
            self.flatline + other.flatline,
        )


def clean_station(series: pd.Series, qc: QCConfig) -> tuple[pd.Series, QCCounts]:
    """Remove impossible readings from one station's hourly series (index: hour).

    * zero or negative PM2.5 is not a measurement of ambient air in these cities;
    * more than ``qc.max_pm25`` µg/m³ is an instrument fault;
    * the same value for ``qc.flatline_hours`` hours in a row is a stuck instrument.
    """
    series = series[~series.index.duplicated(keep="last")].sort_index().astype("float64")
    counts = QCCounts(readings=int(series.notna().sum()))
    if series.empty:
        return series, counts

    full_range = as_ns(pd.date_range(series.index.min(), series.index.max(), freq="h"))
    values = series.reindex(full_range).to_numpy(copy=True)

    not_positive = values <= 0
    too_high = values > qc.max_pm25
    values[not_positive | too_high] = np.nan
    counts.not_positive = int(not_positive.sum())
    counts.too_high = int(too_high.sum())

    # Runs of identical values. NaN != NaN, so a gap always ends a run.
    starts = np.r_[True, values[1:] != values[:-1]]
    run_id = np.cumsum(starts)
    run_length = np.bincount(run_id)[run_id]
    flat = (run_length >= qc.flatline_hours) & ~np.isnan(values)
    values[flat] = np.nan
    counts.flatline = int(flat.sum())

    cleaned = pd.Series(values, index=full_range, name=series.name).dropna()
    return cleaned, counts


def clean_readings(raw: pd.DataFrame, qc: QCConfig) -> tuple[pd.DataFrame, QCCounts]:
    """Apply :func:`clean_station` to every sensor in a (hour, sensor_id, value) frame."""
    total = QCCounts()
    parts = []
    for sensor_id, group in raw.groupby("sensor_id", sort=True):
        cleaned, counts = clean_station(group.set_index("hour")["value"], qc)
        total += counts
        if len(cleaned):
            parts.append(
                pd.DataFrame(
                    {"hour": cleaned.index, "sensor_id": sensor_id, "value": cleaned.to_numpy()}
                )
            )
    if not parts:
        return pd.DataFrame(
            {"hour": pd.DatetimeIndex([], dtype="datetime64[ns]"), "sensor_id": [], "value": []}
        ), total
    return pd.concat(parts, ignore_index=True), total


def city_hourly(clean: pd.DataFrame, min_stations: int) -> pd.DataFrame:
    """One value per hour for the whole city: the median over the stations reporting then.

    The median ignores a single station that reads far too high or too low. An hour with fewer
    than ``min_stations`` stations is left empty rather than guessed from one or two stations.
    Columns: ``pm25`` and ``n_stations``; the index is the hour.
    """
    if clean.empty:
        return pd.DataFrame(
            {"pm25": pd.Series(dtype="float64"), "n_stations": pd.Series(dtype="int64")},
            index=pd.DatetimeIndex([], dtype="datetime64[ns]", name="hour"),
        )
    grouped = clean.groupby("hour")["value"]
    out = pd.DataFrame({"pm25": grouped.median(), "n_stations": grouped.count()})
    out.loc[out["n_stations"] < min_stations, "pm25"] = np.nan
    out.index = as_ns(pd.DatetimeIndex(out.index, name="hour"))
    return out.sort_index()


def daily_mean_of(series: pd.Series, min_hours: int) -> pd.Series:
    """Daily means of any hourly series (index: hour); days with too few hours are NaN."""
    valid = series.dropna()
    if valid.empty:
        return pd.Series(
            dtype="float64", index=pd.DatetimeIndex([], dtype="datetime64[ns]", name="date")
        )
    grouped = valid.groupby(valid.index.normalize())
    out = grouped.mean().where(grouped.count() >= min_hours)
    out.index = as_ns(pd.DatetimeIndex(out.index, name="date"))
    return out.sort_index()


def daily_from_hourly(hourly: pd.DataFrame, min_hours: int) -> pd.DataFrame:
    """The mean of each calendar day's hourly city values; columns ``pm25`` and ``n_hours``.

    A day with fewer than ``min_hours`` valid hours has no value (NaN): a mean over a few night
    hours would not be comparable with a mean over a whole day.
    """
    valid = hourly["pm25"].dropna()
    if valid.empty:
        return pd.DataFrame(
            {"pm25": pd.Series(dtype="float64"), "n_hours": pd.Series(dtype="int64")},
            index=pd.DatetimeIndex([], dtype="datetime64[ns]", name="date"),
        )
    grouped = valid.groupby(valid.index.normalize())
    out = pd.DataFrame({"pm25": grouped.mean(), "n_hours": grouped.count()})
    out.loc[out["n_hours"] < min_hours, "pm25"] = np.nan
    out.index = as_ns(pd.DatetimeIndex(out.index, name="date"))
    return out.sort_index()
