import numpy as np
import pandas as pd
import pytest

from airwatch.weather import WX_FEATURES, daily_weather_features, split_vintages


def hourly(days: int = 2, **overrides) -> pd.DataFrame:
    index = pd.date_range("2026-11-20", periods=days * 24, freq="h")
    base = {
        "temperature_2m": 20 + 5 * np.sin(np.arange(days * 24) / 24 * 2 * np.pi),
        "relative_humidity_2m": 60.0,
        "precipitation": 0.1,
        "surface_pressure": 1005.0,
        "wind_speed_10m": 10.0,
        "wind_direction_10m": 270.0,  # from the west
        "cloud_cover": 40.0,
    }
    base.update(overrides)
    return pd.DataFrame({k: v for k, v in base.items()}, index=index)


def test_a_day_is_summarised_into_the_model_features():
    out = daily_weather_features(hourly())
    assert list(out.columns) == WX_FEATURES
    assert list(out.index) == [pd.Timestamp("2026-11-20"), pd.Timestamp("2026-11-21")]
    first = out.iloc[0]
    assert first["rh_mean"] == pytest.approx(60.0)
    assert first["precip_sum"] == pytest.approx(2.4)
    assert first["pres_mean"] == pytest.approx(1005.0)
    assert first["cloud_mean"] == pytest.approx(40.0)
    assert first["wind_mean"] == pytest.approx(10.0)
    assert first["t2m_range"] == pytest.approx(10.0, abs=0.5)  # a 5-degree sine wave


def test_wind_vector_points_the_way_the_air_moves():
    # Wind "from the west" (270 degrees) blows towards the east; "from the north" blows south.
    west = daily_weather_features(hourly(wind_direction_10m=270.0)).iloc[0]
    north = daily_weather_features(hourly(wind_direction_10m=0.0)).iloc[0]
    assert west["wind_u"] == pytest.approx(10.0)
    assert west["wind_v"] == pytest.approx(0.0, abs=1e-9)
    assert north["wind_v"] == pytest.approx(-10.0)
    assert north["wind_u"] == pytest.approx(0.0, abs=1e-9)


def test_a_day_with_too_few_hours_has_no_summary():
    frame = hourly(days=1).iloc[:10]  # only ten hours of that day
    out = daily_weather_features(frame, min_hours=18)
    assert out.isna().all().all()


def test_missing_variables_leave_their_features_empty():
    frame = hourly().drop(columns=["wind_direction_10m", "cloud_cover"])
    out = daily_weather_features(frame)
    assert out["wind_u"].isna().all() and out["cloud_mean"].isna().all()
    assert out["wind_mean"].notna().all()


def test_precipitation_with_gaps_is_not_summed_over_the_gaps():
    precipitation = np.full(24, 0.5)
    precipitation[:10] = np.nan  # 14 valid hours: under the 18-hour rule
    out = daily_weather_features(hourly(days=1, precipitation=precipitation))
    assert np.isnan(out["precip_sum"].iloc[0])


def test_an_empty_forecast_gives_an_empty_table_with_the_right_columns():
    out = daily_weather_features(pd.DataFrame())
    assert out.empty and list(out.columns) == WX_FEATURES


def test_forecasts_are_split_by_how_far_ahead_they_were_made():
    columns = {
        "temperature_2m__d1": [1.0, 2.0],
        "temperature_2m__d2": [3.0, 4.0],
        "cloud_cover__d1": [5.0, 6.0],
    }
    frame = pd.DataFrame(columns, index=pd.date_range("2026-11-20", periods=2, freq="h"))
    parts = split_vintages(frame, (1, 2, 3))
    assert list(parts[1].columns) == ["temperature_2m", "cloud_cover"]
    assert (
        list(parts[2].columns) == ["temperature_2m"] and parts[2]["temperature_2m"].iloc[0] == 3.0
    )
    assert parts[3].empty
