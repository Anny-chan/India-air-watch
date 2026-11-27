import numpy as np
import pandas as pd

from airwatch.store import Store
from airwatch.weather import WX_FEATURES


def readings(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["hour", "sensor_id", "value"]).assign(
        hour=lambda d: pd.to_datetime(d["hour"]).astype("datetime64[ns]")
    )


def test_readings_are_split_by_month_sorted_and_read_back(tmp_path):
    store = Store(tmp_path)
    store.append_raw(
        "kolkata",
        readings(
            [
                ("2026-11-30 23:00", 2, 70.5),
                ("2026-12-01 00:00", 1, 80.0),
                ("2026-11-30 23:00", 1, 60.25),
            ]
        ),
    )
    assert (tmp_path / "data/raw/openaq/kolkata/2026-11.csv").exists()
    assert (tmp_path / "data/raw/openaq/kolkata/2026-12.csv").exists()
    text = (tmp_path / "data/raw/openaq/kolkata/2026-11.csv").read_text()
    assert text.splitlines() == [
        "hour,sensor_id,value",
        "2026-11-30 23:00,1,60.25",
        "2026-11-30 23:00,2,70.5",
    ]
    back = store.load_raw("kolkata")
    assert list(back["sensor_id"]) == [1, 2, 1]
    assert back["hour"].dtype == "datetime64[ns]"


def test_a_stored_reading_is_replaced_not_duplicated_and_nothing_is_rewritten_when_unchanged(
    tmp_path,
):
    store = Store(tmp_path)
    assert (
        store.append_raw(
            "delhi", readings([("2026-11-20 00:00", 1, 100.0), ("2026-11-20 01:00", 1, 110.0)])
        )
        == 1
    )
    path = tmp_path / "data/raw/openaq/delhi/2026-11.csv"
    stamp = path.stat().st_mtime_ns
    assert (
        store.append_raw("delhi", readings([("2026-11-20 01:00", 1, 110.0)])) == 0
    )  # same value again
    assert path.stat().st_mtime_ns == stamp
    assert (
        store.append_raw("delhi", readings([("2026-11-20 01:00", 1, 115.0)])) == 1
    )  # corrected by the provider
    back = store.load_raw("delhi")
    assert list(back["value"]) == [100.0, 115.0]


def test_loading_can_be_limited_to_a_time_range_and_a_city_with_no_data_is_empty(tmp_path):
    store = Store(tmp_path)
    store.append_raw(
        "delhi", readings([(f"2026-11-20 {h:02d}:00", 1, float(h + 1)) for h in range(6)])
    )
    part = store.load_raw(
        "delhi", start=pd.Timestamp("2026-11-20 02:00"), end=pd.Timestamp("2026-11-20 03:00")
    )
    assert list(part["value"]) == [3.0, 4.0]
    nothing = store.load_raw("mumbai")
    assert nothing.empty and nothing["hour"].dtype == "datetime64[ns]"


def test_stations_and_state_round_trip(tmp_path):
    store = Store(tmp_path)
    assert store.load_stations().empty and store.load_state() == {}
    frame = pd.DataFrame(
        {
            "city": ["kolkata", "delhi"],
            "location_id": [1, 2],
            "sensor_id": [11, 22],
            "name": ["Victoria, Kolkata", "Anand Vihar"],
            "lat": [22.5448, 28.6469],
            "lon": [88.3426, 77.3164],
            "provider": ["WBPCB", "CPCB"],
            "first_hour": pd.to_datetime(["2023-05-01 00:00", None]),
            "last_hour": pd.to_datetime(["2026-11-27 08:00", "2026-11-27 07:00"]),
        }
    )
    store.save_stations(frame)
    back = store.load_stations()
    assert list(back["name"]) == ["Anand Vihar", "Victoria, Kolkata"]  # sorted by city, then sensor
    assert back.loc[back["city"] == "delhi", "first_hour"].isna().all()
    assert back["last_hour"].dtype == "datetime64[ns]"
    store.save_state({"openaq": {"11": {"fetched_to": "2026-11-27 09:00"}}})
    assert store.load_state()["openaq"]["11"]["fetched_to"] == "2026-11-27 09:00"


def vintage(first_day: str, days: int, base: float) -> pd.DataFrame:
    index = pd.date_range(first_day, periods=days, freq="D", name="date")
    return pd.DataFrame({name: base + i for i, name in enumerate(WX_FEATURES)}, index=index)


def test_weather_summaries_are_merged_by_day_and_forecast_age(tmp_path):
    store = Store(tmp_path)
    store.save_weather(
        "kolkata", {1: vintage("2026-11-01", 3, 10.0), 2: vintage("2026-11-01", 3, 20.0)}
    )
    store.save_weather("kolkata", {1: vintage("2026-11-03", 3, 100.0)})  # overlaps on 3 November
    back = store.load_weather("kolkata")
    assert sorted(back) == [1, 2]
    assert list(back[1].index) == list(pd.date_range("2026-11-01", periods=5, freq="D"))
    assert (
        back[1].loc[pd.Timestamp("2026-11-03"), "t2m_mean"] == 100.0
    )  # newer value replaced the old
    assert back[1].loc[pd.Timestamp("2026-11-02"), "t2m_mean"] == 10.0
    assert len(back[2]) == 3
    assert list(back[1].columns) == WX_FEATURES
    assert store.load_weather("nowhere") == {}


def test_cams_daily_values_are_merged(tmp_path):
    store = Store(tmp_path)
    idx = pd.date_range("2026-11-01", periods=3, freq="D").astype("datetime64[ns]")
    store.save_cams("delhi", pd.Series([1.0, 2.0, np.nan], index=idx))
    store.save_cams("delhi", pd.Series([20.0, 30.0], index=idx[1:]))
    back = store.load_cams("delhi")
    assert list(back.values) == [1.0, 20.0, 30.0]
    assert store.load_cams("nowhere").empty
