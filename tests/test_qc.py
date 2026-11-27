import numpy as np
import pandas as pd

from airwatch import qc
from airwatch.config import QCConfig

CFG = QCConfig(max_pm25=1000, flatline_hours=6, min_hours_per_day=18)


def series(values, start="2026-11-20 00:00") -> pd.Series:
    index = pd.date_range(start, periods=len(values), freq="h")
    return pd.Series(values, index=index, dtype="float64")


def test_impossible_values_are_removed_and_counted():
    cleaned, counts = qc.clean_station(series([50.0, 0.0, -3.0, 1500.0, 60.0]), CFG)
    assert list(cleaned.values) == [50.0, 60.0]
    assert (counts.readings, counts.not_positive, counts.too_high, counts.flatline) == (5, 2, 1, 0)
    assert counts.removed == 3


def test_a_stuck_instrument_is_removed_but_a_short_repeat_is_not():
    stuck = [10.0, 20.0] + [55.0] * 6 + [30.0]  # six identical hours: stuck (limit is 6)
    short = [10.0, 20.0] + [55.0] * 5 + [30.0]  # five: could be real
    cleaned_stuck, counts = qc.clean_station(series(stuck), CFG)
    cleaned_short, _ = qc.clean_station(series(short), CFG)
    assert counts.flatline == 6
    assert list(cleaned_stuck.values) == [10.0, 20.0, 30.0]
    assert len(cleaned_short) == len(short)


def test_a_gap_ends_a_run_of_identical_values():
    values = [55.0] * 4 + [np.nan] * 3 + [55.0] * 4  # 8 identical values, but split by a gap
    cleaned, counts = qc.clean_station(series(values), CFG)
    assert counts.flatline == 0 and len(cleaned) == 8


def test_duplicate_hours_and_unsorted_input_are_tolerated():
    s = series([1.0, 2.0, 3.0])
    messy = pd.concat([s.iloc[[2, 0, 1]], s.iloc[[1]] + 10])
    cleaned, _ = qc.clean_station(messy, CFG)
    assert list(cleaned.index) == list(s.index)
    assert cleaned.iloc[1] == 12.0  # the later duplicate wins


def test_an_empty_series_is_fine():
    cleaned, counts = qc.clean_station(pd.Series(dtype="float64", index=pd.DatetimeIndex([])), CFG)
    assert cleaned.empty and counts.readings == 0


def test_every_sensor_is_cleaned_on_its_own():
    hours = pd.date_range("2026-11-20", periods=8, freq="h")
    raw = pd.concat(
        [
            pd.DataFrame(
                {"hour": hours, "sensor_id": 1, "value": [40.0, 41, 42, 43, 44, 45, 46, 47]}
            ),
            pd.DataFrame({"hour": hours, "sensor_id": 2, "value": [9.0] * 8}),  # stuck
        ],
        ignore_index=True,
    )
    cleaned, counts = qc.clean_readings(raw, CFG)
    assert set(cleaned["sensor_id"]) == {1}
    assert counts.flatline == 8 and counts.readings == 16
    empty, _ = qc.clean_readings(raw.iloc[0:0], CFG)
    assert empty.empty


def hourly_values(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["hour", "sensor_id", "value"]).assign(
        hour=lambda d: pd.to_datetime(d["hour"])
    )


def test_the_city_value_is_the_median_so_one_wild_station_does_not_matter():
    raw = hourly_values(
        [
            ("2026-11-20 00:00", 1, 40.0),
            ("2026-11-20 00:00", 2, 44.0),
            ("2026-11-20 00:00", 3, 900.0),
        ]
    )
    out = qc.city_hourly(raw, min_stations=2)
    assert out.loc[pd.Timestamp("2026-11-20 00:00"), "pm25"] == 44.0
    assert out.loc[pd.Timestamp("2026-11-20 00:00"), "n_stations"] == 3


def test_an_hour_with_too_few_stations_is_left_empty():
    raw = hourly_values(
        [
            ("2026-11-20 00:00", 1, 40.0),
            ("2026-11-20 01:00", 1, 41.0),
            ("2026-11-20 01:00", 2, 43.0),
        ]
    )
    out = qc.city_hourly(raw, min_stations=2)
    assert np.isnan(out.loc[pd.Timestamp("2026-11-20 00:00"), "pm25"])
    assert out.loc[pd.Timestamp("2026-11-20 01:00"), "pm25"] == 42.0


def test_city_hourly_of_nothing_is_an_empty_typed_frame():
    out = qc.city_hourly(hourly_values([]), min_stations=2)
    assert out.empty and list(out.columns) == ["pm25", "n_stations"]


def test_a_day_needs_enough_hours_to_have_a_mean():
    hours = pd.date_range("2026-11-20", periods=24 + 10, freq="h")
    hourly = pd.DataFrame(
        {"pm25": np.arange(len(hours), dtype=float) + 1, "n_stations": 3}, index=hours
    )
    out = qc.daily_from_hourly(hourly, min_hours=18)
    first, second = out.loc[pd.Timestamp("2026-11-20")], out.loc[pd.Timestamp("2026-11-21")]
    assert first["n_hours"] == 24 and first["pm25"] == np.mean(np.arange(1, 25))
    assert second["n_hours"] == 10 and np.isnan(second["pm25"])
    assert out.index.name == "date" and out.index.dtype == "datetime64[ns]"


def test_daily_mean_of_a_generic_series():
    hours = pd.date_range("2026-11-20", periods=24, freq="h")
    s = pd.Series(10.0, index=hours)
    s.iloc[:12] = np.nan
    assert qc.daily_mean_of(s, min_hours=6).iloc[0] == 10.0
    assert np.isnan(qc.daily_mean_of(s, min_hours=13).iloc[0])
    assert qc.daily_mean_of(pd.Series(dtype="float64"), 1).empty
