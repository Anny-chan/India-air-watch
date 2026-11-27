import pandas as pd
import pytest

from airwatch import openaq as oq
from airwatch.config import City
from airwatch.http import ApiError, HttpClient
from tests.helpers import FakeResponse, FakeSession, openaq_hour, openaq_location, openaq_page

KOLKATA = City(id="kolkata", name="Kolkata", lat=22.5726, lon=88.3639, radius_m=20000)


def make(replies) -> tuple[oq.OpenAQ, FakeSession]:
    session = FakeSession(replies)
    http = HttpClient(
        name="openaq", session=session, headers={"X-API-Key": "k"}, sleep=lambda s: None
    )
    return oq.OpenAQ(http, "https://api.openaq.org/v3/"), session


# -- finding stations -----------------------------------------------------------------------------


def test_discover_keeps_fixed_stations_with_a_pm25_sensor():
    page = openaq_page(
        [
            openaq_location(11, "Victoria", [(101, "pm25"), (102, "pm10")]),
            openaq_location(12, "Rover", [(103, "pm25")], mobile=True),  # mobile: skipped
            openaq_location(13, "Gas only", [(104, "no2")]),  # no PM2.5: skipped
            openaq_location(
                14, "Jadavpur", [(105, "pm25")], first=None, last=None, provider="WBPCB"
            ),
        ]
    )
    api, session = make([FakeResponse(200, page)])
    stations = api.discover(KOLKATA)

    assert [(s.sensor_id, s.location_id, s.name) for s in stations] == [
        (101, 11, "Victoria"),
        (105, 14, "Jadavpur"),
    ]
    assert stations[0].provider == "CPCB" and stations[1].provider == "WBPCB"
    assert stations[0].city == "kolkata"
    assert stations[0].first_hour == pd.Timestamp("2023-05-01 00:00")
    assert stations[0].last_hour == pd.Timestamp("2026-11-27 08:00")
    assert stations[1].first_hour is None  # unknown dates stay unknown
    request = session.calls[0]
    assert request["url"] == "https://api.openaq.org/v3/locations"
    assert request["params"]["coordinates"] == "22.5726,88.3639"
    assert request["params"]["radius"] == 20000
    assert request["params"]["monitor"] == "true"
    assert request["headers"]["X-API-Key"] == "k"


def test_discover_can_include_low_cost_sensors():
    api, session = make([FakeResponse(200, openaq_page([]))])
    api.monitor_only = False
    assert api.discover(KOLKATA) == []
    assert "monitor" not in session.calls[0]["params"]


def test_discover_reads_every_page_and_removes_duplicates(monkeypatch):
    monkeypatch.setattr(oq, "PAGE_SIZE", 2)
    first = openaq_page(
        [openaq_location(1, "A", [(10, "pm25")]), openaq_location(2, "B", [(20, "pm25")])]
    )
    second = openaq_page([openaq_location(2, "B", [(20, "pm25")])])  # repeated across pages
    api, session = make([FakeResponse(200, first), FakeResponse(200, second)])
    assert [s.sensor_id for s in api.discover(KOLKATA)] == [10, 20]
    assert [c["params"]["page"] for c in session.calls] == [1, 2]


def test_the_station_table_round_trips_with_unknown_dates():
    api, _ = make(
        [
            FakeResponse(
                200,
                openaq_page(
                    [openaq_location(14, "Jadavpur", [(105, "pm25")], first=None, last=None)]
                ),
            )
        ]
    )
    frame = oq.stations_to_frame(api.discover(KOLKATA))
    assert list(frame.columns) == oq.STATION_COLUMNS
    assert frame["first_hour"].isna().all()
    assert frame["first_hour"].dtype == "datetime64[ns]"


# -- hourly values ---------------------------------------------------------------------------


START, END = pd.Timestamp("2026-11-27 00:00"), pd.Timestamp("2026-11-27 06:00")


def test_hours_are_returned_as_ist_hours_and_missing_values_are_skipped():
    results = [
        openaq_hour("2026-11-27 00:00", 80.0),
        openaq_hour("2026-11-27 01:00", None),  # no value: skipped
        openaq_hour("2026-11-27 02:00", 91.5),
        openaq_hour("2026-11-27 03:00", 70.25),
    ]
    api, session = make([FakeResponse(200, openaq_page(results))])
    frame = api.hours(101, START, END)

    assert list(frame["hour"]) == [
        pd.Timestamp("2026-11-27 00:00"),
        pd.Timestamp("2026-11-27 02:00"),
        pd.Timestamp("2026-11-27 03:00"),
    ]
    assert list(frame["value"]) == [80.0, 91.5, 70.25]
    assert frame["hour"].dtype == "datetime64[ns]"
    request = session.calls[0]
    assert request["url"] == "https://api.openaq.org/v3/sensors/101/hours"
    assert request["params"]["datetime_from"] == "2026-11-26T18:30:00Z"
    assert request["params"]["datetime_to"] == "2026-11-27T00:30:00Z"
    assert "date_from" not in request["params"]  # that name belongs to the /days endpoints


def test_hours_follow_the_pages(monkeypatch):
    monkeypatch.setattr(oq, "PAGE_SIZE", 2)
    pages = [
        openaq_page([openaq_hour("2026-11-27 00:00", 1.0), openaq_hour("2026-11-27 01:00", 2.0)]),
        openaq_page([openaq_hour("2026-11-27 02:00", 3.0)], page=2),
    ]
    api, session = make([FakeResponse(200, p) for p in pages])
    frame = api.hours(101, START, END)
    assert list(frame["value"]) == [1.0, 2.0, 3.0]
    assert [c["params"]["page"] for c in session.calls] == [1, 2]


def test_a_repeated_hour_keeps_the_last_value():
    api, _ = make(
        [
            FakeResponse(
                200,
                openaq_page(
                    [openaq_hour("2026-11-27 00:00", 5.0), openaq_hour("2026-11-27 00:00", 6.0)]
                ),
            )
        ]
    )
    assert list(api.hours(101, START, END)["value"]) == [6.0]


def test_an_empty_answer_gives_an_empty_typed_frame():
    api, _ = make([FakeResponse(200, openaq_page([]))])
    frame = api.hours(101, START, END)
    assert frame.empty
    assert frame["hour"].dtype == "datetime64[ns]"
    assert frame["value"].dtype == "float64"


def test_data_outside_the_requested_window_is_refused():
    # If the server ignored the date filter we would otherwise store the wrong hours.
    far = [openaq_hour("2025-01-01 00:00", 10.0)]
    api, _ = make([FakeResponse(200, openaq_page(far))])
    with pytest.raises(ApiError, match="date filter was ignored"):
        api.hours(101, START, END)


def test_a_sensor_that_is_not_pm25_is_refused():
    api, _ = make(
        [FakeResponse(200, openaq_page([openaq_hour("2026-11-27 00:00", 10.0, parameter="no2")]))]
    )
    with pytest.raises(ApiError, match="expected 'pm25'"):
        api.hours(101, START, END)


def test_an_answer_that_is_not_an_object_is_an_error():
    api, _ = make([FakeResponse(200, [1, 2, 3])])
    with pytest.raises(ApiError, match="unexpected answer"):
        api.hours(101, START, END)
