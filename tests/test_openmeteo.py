import pandas as pd
import pytest

from airwatch.config import WeatherConfig
from airwatch.http import ApiError, HttpClient
from airwatch.openmeteo import OpenMeteo
from tests.helpers import FakeResponse, FakeSession, hourly_payload

CFG = WeatherConfig(
    variables=("temperature_2m", "wind_speed_10m"), previous_days=(1, 2), chunk_days=7
)


def make(replies) -> tuple[OpenMeteo, FakeSession]:
    session = FakeSession(replies)
    return OpenMeteo(HttpClient(name="om", session=session, sleep=lambda s: None), CFG), session


def test_previous_runs_asks_for_each_variable_at_each_age_and_names_the_columns():
    columns = {
        "temperature_2m_previous_day1": 20.0,
        "temperature_2m_previous_day2": 21.0,
        "wind_speed_10m_previous_day1": 5.0,
        "wind_speed_10m_previous_day2": 6.0,
    }
    api, session = make([FakeResponse(200, hourly_payload("2026-11-20 00:00", 24, columns))])
    frame = api.previous_runs(22.57, 88.36, pd.Timestamp("2026-11-20"), pd.Timestamp("2026-11-20"))

    asked = session.calls[0]["params"]
    assert asked["hourly"].split(",") == [
        "temperature_2m_previous_day1",
        "temperature_2m_previous_day2",
        "wind_speed_10m_previous_day1",
        "wind_speed_10m_previous_day2",
    ]
    assert (asked["start_date"], asked["end_date"], asked["timezone"]) == (
        "2026-11-20",
        "2026-11-20",
        "Asia/Kolkata",
    )
    assert set(frame.columns) == {
        "temperature_2m__d1",
        "temperature_2m__d2",
        "wind_speed_10m__d1",
        "wind_speed_10m__d2",
    }
    assert len(frame) == 24
    assert frame.index[0] == pd.Timestamp("2026-11-20 00:00")
    assert frame.index.dtype == "datetime64[ns]"
    assert frame["temperature_2m__d2"].iloc[0] == 21.0


def test_long_periods_are_fetched_in_chunks_and_joined_without_overlap():
    def reply(url, params):
        start = pd.Timestamp(params["start_date"])
        days = (pd.Timestamp(params["end_date"]) - start).days + 1
        cols = {f"{v}_previous_day{n}": 1.0 for v in CFG.variables for n in CFG.previous_days}
        return FakeResponse(200, hourly_payload(str(start.date()) + " 00:00", days * 24, cols))

    api, session = make(reply)
    frame = api.previous_runs(22.57, 88.36, pd.Timestamp("2026-11-01"), pd.Timestamp("2026-11-20"))
    assert [(c["params"]["start_date"], c["params"]["end_date"]) for c in session.calls] == [
        ("2026-11-01", "2026-11-07"),
        ("2026-11-08", "2026-11-14"),
        ("2026-11-15", "2026-11-20"),
    ]
    assert len(frame) == 20 * 24
    assert frame.index.is_unique and frame.index.is_monotonic_increasing


def refused_before(first: str, last: str = "2026-11-30"):
    """An archive that holds only first..last and says so, as Open-Meteo words it."""

    def reply(url, params):
        start = pd.Timestamp(params["start_date"])
        if start < pd.Timestamp(first):
            reason = f"Parameter 'start_date' is out of allowed range from {first} to {last}"
            return FakeResponse(400, {"error": True, "reason": reason})
        days = (pd.Timestamp(params["end_date"]) - start).days + 1
        cols = {f"{v}_previous_day{n}": 1.0 for v in CFG.variables for n in CFG.previous_days}
        return FakeResponse(200, hourly_payload(str(start.date()) + " 00:00", days * 24, cols))

    return reply


def test_dates_before_the_start_of_the_archive_are_replaced_by_the_part_it_holds():
    api, session = make(refused_before("2026-11-10"))
    frame = api.previous_runs(22.57, 88.36, pd.Timestamp("2026-11-01"), pd.Timestamp("2026-11-20"))
    asked = [(c["params"]["start_date"], c["params"]["end_date"]) for c in session.calls]
    assert asked == [
        ("2026-11-01", "2026-11-07"),  # refused, and nothing of it is archived: not asked again
        ("2026-11-08", "2026-11-14"),  # refused, partly archived ...
        ("2026-11-10", "2026-11-14"),  # ... so only that part is asked for
        ("2026-11-15", "2026-11-20"),
    ]
    assert frame.index.min() == pd.Timestamp("2026-11-10 00:00") and len(frame) == 11 * 24


def test_an_archive_that_holds_none_of_the_period_gives_an_empty_frame():
    api, _ = make(refused_before("2027-01-01", "2027-12-31"))
    frame = api.previous_runs(22.57, 88.36, pd.Timestamp("2026-11-01"), pd.Timestamp("2026-11-07"))
    assert frame.empty


def test_other_refusals_are_errors_and_are_not_retried():
    reply = FakeResponse(400, {"error": True, "reason": "Data corrupted at path ''"})
    api, session = make([reply])
    with pytest.raises(ApiError, match="HTTP 400"):
        api.previous_runs(22.57, 88.36, pd.Timestamp("2026-11-01"), pd.Timestamp("2026-11-07"))
    assert len(session.calls) == 1


def test_null_values_become_nan_and_a_missing_variable_becomes_an_empty_column():
    cols = {
        "temperature_2m_previous_day1": [1.0, None, 3.0] + [None] * 21
    }  # nothing else was returned
    api, _ = make([FakeResponse(200, hourly_payload("2026-11-20 00:00", 24, cols))])
    frame = api.previous_runs(22.57, 88.36, pd.Timestamp("2026-11-20"), pd.Timestamp("2026-11-20"))
    assert frame["temperature_2m__d1"].isna().sum() == 22
    assert frame["wind_speed_10m__d2"].isna().all()


def test_forecast_uses_plain_variable_names():
    cols = {"temperature_2m": 25.0, "wind_speed_10m": 7.0}
    api, session = make([FakeResponse(200, hourly_payload("2026-11-27 00:00", 72, cols))])
    frame = api.forecast(22.57, 88.36, days=3)
    assert list(frame.columns) == ["temperature_2m", "wind_speed_10m"]
    assert len(frame) == 72
    assert session.calls[0]["params"]["forecast_days"] == 3
    assert session.calls[0]["params"]["hourly"] == "temperature_2m,wind_speed_10m"


def test_cams_returns_a_series_named_pm25():
    api, session = make(
        [FakeResponse(200, hourly_payload("2026-11-27 00:00", 48, {"pm2_5": 33.0}))]
    )
    series = api.cams(22.57, 88.36, past_days=1, forecast_days=1)
    assert series.name == "pm25" and len(series) == 48 and series.iloc[0] == 33.0
    assert session.calls[0]["params"]["past_days"] == 1
    assert session.calls[0]["params"]["hourly"] == "pm2_5"


@pytest.mark.parametrize(
    "payload", [{"error": True, "reason": "Cannot initialize"}, {"hourly": {"time": []}}, [1]]
)
def test_answers_without_data_are_errors(payload):
    api, _ = make([FakeResponse(200, payload)])
    with pytest.raises(ApiError, match="open-meteo"):
        api.forecast(22.57, 88.36)


def test_a_column_of_the_wrong_length_is_an_error():
    payload = hourly_payload("2026-11-27 00:00", 24, {"temperature_2m": 1.0, "wind_speed_10m": 1.0})
    payload["hourly"]["wind_speed_10m"] = [1.0] * 5
    api, _ = make([FakeResponse(200, payload)])
    with pytest.raises(ApiError, match="has 5 values, expected 24"):
        api.forecast(22.57, 88.36)
