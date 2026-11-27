"""Building the training table: every row holds only what was known when its forecast was issued.

The rule that makes a forecasting project honest is that a prediction made on the morning of day
D may use nothing that happened on D or later. Here that rule is built into the table itself:

* a row is identified by its *issue date* D, the morning the forecast is made;
* the target is the 24-hour mean PM2.5 of day D + lead (lead 0 is the issue day itself);
* PM2.5 features only look at days before D (``shift(1)`` before any rolling window);
* the weather features of the target day come from a forecast that was made at least
  ``(lead + 1) * 24`` hours before the target hours (the "previous day N" forecasts), so they
  existed on the morning of D;
* calendar features depend only on the date.

``tests/test_features.py`` checks the rule by destroying all data from D onwards and verifying
that the row for D does not change.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .timeutil import as_ns, day, day_range
from .weather import WX_FEATURES

PM_FEATURES = [
    "pm_lag1",
    "pm_lag2",
    "pm_lag3",
    "pm_mean3",
    "pm_mean7",
    "pm_mean30",
    "pm_std7",
    "pm_diff1",
    "pm_last6h",
]
CALENDAR_FEATURES = ["doy_sin", "doy_cos", "dow", "diwali_offset"]
FEATURES_NO_WEATHER = PM_FEATURES + CALENDAR_FEATURES
FEATURES_ALL = FEATURES_NO_WEATHER + WX_FEATURES
DIWALI_WINDOW_DAYS = 5


def vintage_for_lead(lead: int) -> int:
    """Which "forecast made N days ahead" a lead needs: N = lead + 1.

    The target day's hours lie between ``lead * 24`` and ``(lead + 1) * 24`` hours after midnight
    at the start of the issue day. A forecast made ``(lead + 1) * 24`` hours before an hour was
    therefore made before the issue day began, for every hour of the target day.
    """
    return lead + 1


def pm_features(
    daily: pd.Series, hourly: pd.Series | None, issue_days: pd.DatetimeIndex
) -> pd.DataFrame:
    """PM2.5 features for each issue day, built from days strictly before it."""
    series = daily.reindex(issue_days)  # days after the last issue day are cut off here
    yesterday = series.shift(1)
    out = pd.DataFrame(index=issue_days)
    out["pm_lag1"] = yesterday
    out["pm_lag2"] = series.shift(2)
    out["pm_lag3"] = series.shift(3)
    out["pm_mean3"] = yesterday.rolling(3, min_periods=2).mean()
    out["pm_mean7"] = yesterday.rolling(7, min_periods=4).mean()
    out["pm_mean30"] = yesterday.rolling(30, min_periods=15).mean()
    out["pm_std7"] = yesterday.rolling(7, min_periods=4).std()
    out["pm_diff1"] = out["pm_lag1"] - out["pm_lag2"]

    out["pm_last6h"] = np.nan
    if hourly is not None and len(hourly):
        evening = hourly.dropna()
        evening = evening[evening.index.hour >= 18]
        grouped = evening.groupby(evening.index.normalize())
        last6 = grouped.mean().where(grouped.count() >= 4)
        last6.index = as_ns(pd.DatetimeIndex(last6.index))
        out["pm_last6h"] = last6.reindex(issue_days).shift(1)
    return out


def calendar_features(dates: pd.DatetimeIndex, diwali_days: Sequence[pd.Timestamp]) -> pd.DataFrame:
    """Features that depend only on the target date itself."""
    angle = 2 * np.pi * (dates.day_of_year.to_numpy() - 1) / 365.25
    out = pd.DataFrame(
        {"doy_sin": np.sin(angle), "doy_cos": np.cos(angle), "dow": dates.day_of_week.to_numpy()},
        index=dates,
    )
    offset = np.full(len(dates), np.nan)
    if len(diwali_days) and len(dates):
        gaps = np.vstack([(dates - d).days.to_numpy() for d in diwali_days])
        nearest = gaps[np.abs(gaps).argmin(axis=0), np.arange(len(dates))]
        offset = np.where(np.abs(nearest) <= DIWALI_WINDOW_DAYS, nearest, np.nan)
    out["diwali_offset"] = offset
    return out


def build_table(
    daily: pd.Series,
    hourly: pd.Series | None,
    weather: pd.DataFrame | None,
    lead: int,
    diwali_days: Sequence[pd.Timestamp],
    through: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """One row per issue day: the features known that morning, the target and its date.

    ``weather`` holds daily weather summaries indexed by the *target* date, taken from the forecast
    that was made ``(lead + 1) * 24`` hours ahead. ``through`` is the last issue day to include
    (default: the last day with data); data after it is ignored.
    """
    last = day(through) if through is not None else daily.index.max()
    issue_days = day_range(daily.index.min(), last)
    target_days = issue_days + pd.Timedelta(days=lead)

    table = pm_features(daily, hourly, issue_days)
    calendar = calendar_features(target_days, diwali_days)
    for column in CALENDAR_FEATURES:
        table[column] = calendar[column].to_numpy()

    wx = pd.DataFrame(index=target_days, columns=WX_FEATURES, dtype="float64")
    if weather is not None and len(weather):
        wx = weather.reindex(columns=WX_FEATURES).reindex(target_days)
    for column in WX_FEATURES:
        table[column] = wx[column].to_numpy()

    table["target_date"] = target_days
    table["y"] = daily.reindex(target_days).to_numpy()
    table.index.name = "issue_date"
    return table


def usable_rows(table: pd.DataFrame, *, with_weather: bool) -> pd.Series:
    """Rows where the target is known and, if asked, the weather features exist."""
    ok = table["y"].notna()
    if with_weather:
        ok &= table["t2m_mean"].notna() & table["wind_mean"].notna()
    return ok
