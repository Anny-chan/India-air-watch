"""Time handling.

Everything inside the project is Indian Standard Time (IST, UTC+05:30). India has no daylight
saving, so a timestamp without a time zone is unambiguous. Timestamps from other systems are
converted once, at the edge, by the functions in this module.

Conventions used everywhere:

* an *hour* is the timestamp at the start of the hour, in IST ("2026-11-27 09:00" is 09:00-10:00);
* a *day* is a calendar day in IST, a pandas Timestamp at midnight;
* every datetime column and index is ``datetime64[ns]``, whatever the pandas version defaults to.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

IST_OFFSET = pd.Timedelta(hours=5, minutes=30)
HOUR_FORMAT = "%Y-%m-%d %H:%M"
DAY_FORMAT = "%Y-%m-%d"
_ONE_HOUR = pd.Timedelta(hours=1)
_ONE_DAY = pd.Timedelta(days=1)


def as_ns(values):
    """Return a datetime Series/Index/Timestamp with nanosecond resolution and no time zone."""
    if isinstance(values, pd.Timestamp):
        return pd.Timestamp(values).as_unit("ns")
    return values.astype("datetime64[ns]")


def day(value) -> pd.Timestamp:
    """The calendar day (midnight, nanosecond resolution) of a date, string or Timestamp."""
    if isinstance(value, date) and not isinstance(value, pd.Timestamp):
        value = pd.Timestamp(value)
    return as_ns(pd.Timestamp(value).normalize())


def day_range(start, end) -> pd.DatetimeIndex:
    """Every day from ``start`` to ``end`` inclusive."""
    return as_ns(pd.date_range(day(start), day(end), freq="D"))


def parse_hours(texts) -> pd.DatetimeIndex | pd.Series:
    """Parse the project's own 'YYYY-MM-DD HH:MM' strings."""
    return as_ns(pd.to_datetime(texts, format=HOUR_FORMAT))


def parse_days(texts) -> pd.DatetimeIndex | pd.Series:
    return as_ns(pd.to_datetime(texts, format=DAY_FORMAT))


def format_hours(values):
    """Hours as 'YYYY-MM-DD HH:MM' text (a Series if given a Series, else an Index)."""
    text = pd.DatetimeIndex(values).strftime(HOUR_FORMAT)
    return pd.Series(text, index=values.index) if isinstance(values, pd.Series) else text


def utc_text_to_ist_hour(text: str) -> pd.Timestamp:
    """'2026-11-27T03:30:00Z' (or any ISO text with an offset) -> the IST hour it falls in.

    Hours are floored: a reading that starts at 03:30 UTC (09:00 IST) belongs to the IST hour
    starting at 09:00. A reading that starts on a UTC hour boundary (04:00 UTC = 09:30 IST) is
    placed in the IST hour 09:00; each such reading still gets its own hour, none are merged.
    """
    stamp = pd.Timestamp(text)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return as_ns((stamp + IST_OFFSET).floor("h"))


def ist_to_utc_text(stamp: pd.Timestamp) -> str:
    """An IST timestamp as the 'YYYY-MM-DDTHH:MM:SSZ' text that web APIs expect."""
    return (pd.Timestamp(stamp) - IST_OFFSET).strftime("%Y-%m-%dT%H:%M:%SZ")


def now_ist() -> pd.Timestamp:
    """The current IST time (no time zone attached)."""
    return as_ns(pd.Timestamp.now(tz="UTC").tz_localize(None) + IST_OFFSET)


def today_ist() -> pd.Timestamp:
    return day(now_ist())


def last_complete_hour(now: pd.Timestamp) -> pd.Timestamp:
    """The latest hour that has fully passed at ``now``."""
    return as_ns(pd.Timestamp(now).floor("h") - _ONE_HOUR)


def days_between(first, last) -> int:
    return int((day(last) - day(first)) / _ONE_DAY)
