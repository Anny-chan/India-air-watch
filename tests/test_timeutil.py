import pandas as pd
import pytest

from airwatch import timeutil as tu


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2026-11-27T03:30:00Z", "2026-11-27 09:00"),  # starts exactly on an IST hour
        ("2026-11-27T04:00:00Z", "2026-11-27 09:00"),  # starts half past: still the 09:00 hour
        ("2026-11-27T09:00:00+05:30", "2026-11-27 09:00"),
        ("2026-11-26T18:30:00Z", "2026-11-27 00:00"),  # IST midnight belongs to the new day
        ("2026-11-26T18:29:00+00:00", "2026-11-26 23:00"),
    ],
)
def test_utc_text_becomes_the_ist_hour_it_falls_in(text, expected):
    assert tu.utc_text_to_ist_hour(text) == pd.Timestamp(expected)


def test_each_utc_hour_boundary_reading_gets_its_own_ist_hour():
    # Readings that start on UTC hour boundaries are 30 minutes off the IST hours; none may merge.
    hours = [tu.utc_text_to_ist_hour(f"2026-11-27T{h:02d}:00:00Z") for h in range(0, 6)]
    assert len(set(hours)) == 6


def test_ist_to_utc_text_is_the_inverse():
    stamp = pd.Timestamp("2026-11-27 09:00")
    assert tu.ist_to_utc_text(stamp) == "2026-11-27T03:30:00Z"
    assert tu.utc_text_to_ist_hour(tu.ist_to_utc_text(stamp)) == stamp


def test_timestamps_have_nanosecond_resolution_whatever_pandas_defaults_to():
    assert tu.utc_text_to_ist_hour("2026-11-27T03:30:00Z").unit == "ns"
    assert tu.day("2026-11-27").unit == "ns"
    assert tu.day_range("2026-11-01", "2026-11-03").dtype == "datetime64[ns]"
    assert tu.parse_hours(pd.Series(["2026-11-27 09:00"])).dtype == "datetime64[ns]"
    assert tu.now_ist().unit == "ns"


def test_day_drops_the_time_and_accepts_dates_and_strings():
    assert tu.day("2026-11-27 13:45") == pd.Timestamp("2026-11-27")
    assert tu.day(pd.Timestamp("2026-11-27 23:59")) == pd.Timestamp("2026-11-27")
    import datetime

    assert tu.day(datetime.date(2026, 11, 27)) == pd.Timestamp("2026-11-27")


def test_hours_round_trip_through_text():
    hours = pd.DatetimeIndex(["2026-11-27 09:00", "2026-11-27 10:00"])
    text = tu.format_hours(hours)
    assert list(text) == ["2026-11-27 09:00", "2026-11-27 10:00"]
    assert list(tu.parse_hours(pd.Series(text))) == list(hours)
    as_series = tu.format_hours(pd.Series(hours, index=[5, 6]))
    assert list(as_series.index) == [5, 6]


def test_last_complete_hour_is_the_hour_before_the_current_one():
    assert tu.last_complete_hour(pd.Timestamp("2026-11-27 09:30")) == pd.Timestamp(
        "2026-11-27 08:00"
    )
    assert tu.last_complete_hour(pd.Timestamp("2026-11-27 09:00")) == pd.Timestamp(
        "2026-11-27 08:00"
    )


def test_days_between():
    assert tu.days_between("2026-11-20", "2026-11-27") == 7
