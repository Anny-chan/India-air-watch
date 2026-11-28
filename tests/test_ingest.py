import numpy as np
import pandas as pd
import pytest

from airwatch import ingest
from airwatch.http import ApiError, AuthError, BudgetExhausted
from airwatch.openaq import Station
from airwatch.store import Store
from airwatch.weather import WX_FEATURES
from tests.helpers import make_config

NOW = pd.Timestamp("2026-11-27 09:30")


def station(city="kolkata", sensor=11, first=None, last=None, name="Victoria") -> Station:
    return Station(
        city,
        sensor // 10,
        sensor,
        name,
        22.5,
        88.3,
        "CPCB",
        pd.Timestamp(first) if first else None,
        pd.Timestamp(last) if last else None,
    )


class StubOpenAQ:
    """Stands in for the OpenAQ client: returns one reading per hour, or fails as scripted."""

    def __init__(self, stations=None, fail_on=None):
        self.stations = stations or {}
        self.fail_on = fail_on or {}  # sensor_id -> exception to raise
        self.calls: list[tuple[int, pd.Timestamp, pd.Timestamp]] = []
        self.discoveries = 0
        self.active_since: list[pd.Timestamp | None] = []

    def discover(self, city, active_since=None):
        self.discoveries += 1
        self.active_since.append(active_since)
        result = self.stations[city.id]
        if isinstance(result, Exception):
            raise result
        return result

    def hours(self, sensor_id, start, end):
        self.calls.append((sensor_id, start, end))
        error = self.fail_on.get(sensor_id)
        if isinstance(error, list):  # a script: raise the next scripted error, then behave
            error = error.pop(0) if error else None
        if error is not None:
            raise error
        hours = pd.date_range(start, end - pd.Timedelta(hours=1), freq="h")
        return pd.DataFrame(
            {"hour": hours.astype("datetime64[ns]"), "value": np.full(len(hours), 50.0)}
        )


# -- windows -----------------------------------------------------------------------------------


def test_windows_cover_the_period_without_gaps_and_stop_exactly_at_the_end():
    start, end = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-04-11")
    windows = ingest.plan_windows(start, end, 40)
    assert windows[0][0] == start and windows[-1][1] == end
    assert all(a[1] == b[0] for a, b in zip(windows, windows[1:], strict=False))
    assert all(stop - begin <= pd.Timedelta(days=40) for begin, stop in windows)
    assert len(windows) == 3
    assert ingest.plan_windows(end, start, 40) == []


def sensor_row(**kwargs) -> pd.Series:
    row = station(**kwargs)
    return pd.Series(
        {
            "sensor_id": row.sensor_id,
            "first_hour": row.first_hour or pd.NaT,
            "last_hour": row.last_hour or pd.NaT,
        }
    )


def test_a_new_sensor_is_downloaded_from_the_start_of_the_history():
    cfg = make_config()
    start, end = ingest.sensor_window(sensor_row(), cfg, {}, NOW)
    assert start == pd.Timestamp("2024-01-01") and end == pd.Timestamp("2026-11-27 09:00")


def test_a_sensor_is_not_asked_for_data_from_before_it_existed():
    cfg = make_config()
    start, _ = ingest.sensor_window(sensor_row(first="2025-03-05 13:00"), cfg, {}, NOW)
    assert start == pd.Timestamp("2025-03-05 00:00")


def test_a_known_sensor_re_reads_the_last_week_because_values_arrive_late():
    cfg = make_config()
    state = {"openaq": {"11": {"fetched_to": "2026-11-27 06:00"}}}
    start, end = ingest.sensor_window(sensor_row(), cfg, state, NOW)
    assert start == pd.Timestamp("2026-11-20 06:00") and end == pd.Timestamp("2026-11-27 09:00")


def test_a_never_downloaded_sensor_that_stopped_before_the_history_window_is_skipped():
    cfg = make_config()
    assert ingest.sensor_window(sensor_row(last="2023-06-01 00:00"), cfg, {}, NOW) is None


def test_a_downloaded_sensor_is_asked_again_even_if_the_weekly_station_table_looks_old():
    """The table is refreshed weekly (and a failed refresh keeps the old one), so its "last
    reading" can be older than the re-read window while the sensor is perfectly alive."""
    cfg = make_config()
    state = {"openaq": {"11": {"fetched_to": "2026-11-27 06:00"}}}
    window = ingest.sensor_window(sensor_row(last="2026-11-12 00:00"), cfg, state, NOW)
    assert window == (pd.Timestamp("2026-11-20 06:00"), pd.Timestamp("2026-11-27 09:00"))


# -- downloading ---------------------------------------------------------------------------------


def small_config():
    return make_config(history_start="2026-11-01", openaq={"chunk_days": 10})


def stations_frame(*stations: Station) -> pd.DataFrame:
    from airwatch.openaq import stations_to_frame

    return stations_to_frame(list(stations))


def test_a_first_download_walks_the_history_in_chunks_and_remembers_where_it_got_to(tmp_path):
    cfg, store = small_config(), Store(tmp_path)
    api = StubOpenAQ()
    frame = stations_frame(station(sensor=11), station(sensor=12, name="Jadavpur"))
    summary = ingest.ingest_city(cfg, cfg.city("kolkata"), api, store, frame, NOW)

    assert summary.sensors == 2 and not summary.stopped_early and not summary.failed_sensors
    per_sensor = [c for c in api.calls if c[0] == 11]
    assert [(s.strftime("%m-%d %H"), e.strftime("%m-%d %H")) for _, s, e in per_sensor] == [
        ("11-01 00", "11-11 00"),
        ("11-11 00", "11-21 00"),
        ("11-21 00", "11-27 09"),
    ]
    assert store.load_state()["openaq"]["11"]["fetched_to"] == "2026-11-27 09:00"
    raw = store.load_raw("kolkata")
    assert len(raw) == 2 * 26 * 24 + 2 * 9  # 26 days + 9 hours, two sensors
    assert summary.rows == len(raw)


def test_the_next_run_only_asks_for_the_last_week(tmp_path):
    cfg, store = small_config(), Store(tmp_path)
    frame = stations_frame(station(sensor=11))
    ingest.ingest_city(cfg, cfg.city("kolkata"), StubOpenAQ(), store, frame, NOW)

    api = StubOpenAQ()
    ingest.ingest_city(cfg, cfg.city("kolkata"), api, store, frame, NOW + pd.Timedelta(days=1))
    assert len(api.calls) == 1
    _, start, end = api.calls[0]
    assert start == pd.Timestamp("2026-11-20 09:00") and end == pd.Timestamp("2026-11-28 09:00")
    assert len(store.load_raw("kolkata")) == 27 * 24 + 9  # still no duplicates


def test_running_out_of_requests_stops_cleanly_and_the_next_run_carries_on(tmp_path):
    cfg, store = small_config(), Store(tmp_path)
    frame = stations_frame(station(sensor=11), station(sensor=12, name="Jadavpur"))
    first = StubOpenAQ(fail_on={11: [None, BudgetExhausted("hourly limit")]})
    summary = ingest.ingest_city(cfg, cfg.city("kolkata"), first, store, frame, NOW)

    assert summary.stopped_early and "hourly limit" in summary.message
    assert [c[0] for c in first.calls] == [11, 11]  # sensor 12 was never reached
    assert (
        store.load_state()["openaq"]["11"]["fetched_to"] == "2026-11-11 00:00"
    )  # one chunk was saved

    second = StubOpenAQ()
    done = ingest.ingest_city(cfg, cfg.city("kolkata"), second, store, frame, NOW)
    assert not done.stopped_early
    resumed = [c for c in second.calls if c[0] == 11]
    assert resumed[0][1] == pd.Timestamp(
        "2026-11-04 00:00"
    )  # saved position (11-11) minus the 7-day overlap
    assert {c[0] for c in second.calls} == {11, 12}


def test_one_failing_sensor_does_not_stop_the_others(tmp_path):
    cfg, store = small_config(), Store(tmp_path)
    frame = stations_frame(station(sensor=11), station(sensor=12, name="Jadavpur"))
    api = StubOpenAQ(fail_on={11: ApiError("boom")})
    summary = ingest.ingest_city(cfg, cfg.city("kolkata"), api, store, frame, NOW)
    assert summary.failed_sensors == [11]
    assert set(store.load_raw("kolkata")["sensor_id"]) == {12}


def test_a_rejected_api_key_stops_everything(tmp_path):
    cfg, store = small_config(), Store(tmp_path)
    frame = stations_frame(station(sensor=11))
    with pytest.raises(AuthError):
        ingest.ingest_city(
            cfg,
            cfg.city("kolkata"),
            StubOpenAQ(fail_on={11: AuthError("bad key")}),
            store,
            frame,
            NOW,
        )


def test_a_sensor_with_no_new_data_still_moves_its_position_forward(tmp_path):
    class Empty(StubOpenAQ):
        def hours(self, sensor_id, start, end):
            self.calls.append((sensor_id, start, end))
            return pd.DataFrame(
                {"hour": pd.Series(dtype="datetime64[ns]"), "value": pd.Series(dtype="float64")}
            )

    cfg, store = small_config(), Store(tmp_path)
    ingest.ingest_city(
        cfg, cfg.city("kolkata"), Empty(), store, stations_frame(station(sensor=11)), NOW
    )
    assert store.load_state()["openaq"]["11"]["fetched_to"] == "2026-11-27 09:00"


# -- station lists -------------------------------------------------------------------------------


def test_stations_are_looked_up_once_a_week(tmp_path):
    cfg, store = make_config(), Store(tmp_path)
    api = StubOpenAQ(
        stations={c.id: [station(city=c.id, sensor=11 + i * 100)] for i, c in enumerate(cfg.cities)}
    )
    frame = ingest.refresh_stations(cfg, api, store, NOW)
    assert api.discoveries == 3 and len(frame) == 3

    ingest.refresh_stations(cfg, api, store, NOW + pd.Timedelta(days=3))
    assert api.discoveries == 3  # still fresh
    ingest.refresh_stations(cfg, api, store, NOW + pd.Timedelta(days=8))
    assert api.discoveries == 6
    ingest.refresh_stations(cfg, api, store, NOW + pd.Timedelta(days=9), force=True)
    assert api.discoveries == 9
    assert len(store.load_stations()) == 3


def test_the_lookup_leaves_out_sensors_that_stopped_before_the_history_starts(tmp_path):
    cfg, store = make_config(), Store(tmp_path)
    api = StubOpenAQ(stations={c.id: [station(city=c.id)] for c in cfg.cities})
    ingest.refresh_stations(cfg, api, store, NOW)
    assert api.active_since == [cfg.start] * 3


def test_a_failed_lookup_is_tried_again_on_the_next_run_not_a_week_later(tmp_path):
    cfg, store = make_config(), Store(tmp_path)
    good = {c.id: [station(city=c.id, sensor=11 + i * 100)] for i, c in enumerate(cfg.cities)}
    broken = {**good, "delhi": ApiError("temporarily down")}
    ingest.refresh_stations(cfg, StubOpenAQ(stations=broken), store, NOW)
    assert "stations_refreshed" not in store.load_state()

    api = StubOpenAQ(stations=good)
    ingest.refresh_stations(cfg, api, store, NOW + pd.Timedelta(days=1))
    assert api.discoveries == 3  # asked again the very next day
    assert "stations_refreshed" in store.load_state()
    ingest.refresh_stations(cfg, api, store, NOW + pd.Timedelta(days=2))
    assert api.discoveries == 3  # and now it is fresh for a week


def test_a_city_whose_lookup_fails_keeps_its_old_stations(tmp_path):
    cfg, store = make_config(), Store(tmp_path)
    good = {c.id: [station(city=c.id, sensor=11 + i * 100)] for i, c in enumerate(cfg.cities)}
    ingest.refresh_stations(cfg, StubOpenAQ(stations=good), store, NOW)

    broken = dict(good)
    broken["delhi"] = ApiError("temporarily down")
    frame = ingest.refresh_stations(
        cfg, StubOpenAQ(stations=broken), store, NOW + pd.Timedelta(days=8)
    )
    assert sorted(frame["city"]) == ["bengaluru", "delhi", "kolkata"]


def test_a_city_with_no_stations_is_reported_but_not_fatal(tmp_path, caplog):
    cfg, store = make_config(), Store(tmp_path)
    api = StubOpenAQ(stations={"kolkata": [station()], "delhi": [], "bengaluru": []})
    with caplog.at_level("WARNING"):
        frame = ingest.refresh_stations(cfg, api, store, NOW)
    assert list(frame["city"]) == ["kolkata"]
    assert "no PM2.5 stations found" in caplog.text


# -- weather -----------------------------------------------------------------------------------


class StubMeteo:
    def __init__(self, fail_on_call=None):
        self.calls = []
        self.fail_on_call = fail_on_call  # the number of the call that times out, 1-based

    def previous_runs(self, lat, lon, start, end):
        self.calls.append((start, end))
        if self.fail_on_call == len(self.calls):
            raise ApiError("open-meteo: network error after 5 tries: Read timed out")
        index = pd.date_range(start, end + pd.Timedelta(hours=23), freq="h")
        columns = {f"{v}__d{n}": 20.0 for v in make_config().weather.variables for n in (1, 2, 3)}
        return pd.DataFrame(columns, index=index)

    def cams(self, lat, lon, past_days, forecast_days):
        index = pd.date_range("2026-11-20", "2026-11-27 23:00", freq="h")
        return pd.Series(40.0, index=index, name="pm25")


def test_weather_is_downloaded_once_and_then_only_the_recent_days(tmp_path):
    cfg, store = make_config(history_start="2026-11-20"), Store(tmp_path)
    meteo = StubMeteo()
    days = ingest.sync_weather(cfg, meteo, store, cfg.city("kolkata"), NOW)
    assert meteo.calls == [(pd.Timestamp("2026-11-20"), pd.Timestamp("2026-11-27"))]
    assert days == 8
    stored = store.load_weather("kolkata")
    assert sorted(stored) == [1, 2, 3] and list(stored[1].columns) == WX_FEATURES

    ingest.sync_weather(cfg, meteo, store, cfg.city("kolkata"), NOW + pd.Timedelta(days=1))
    assert meteo.calls[1] == (
        pd.Timestamp("2026-11-24"),
        pd.Timestamp("2026-11-28"),
    )  # last day - 3
    assert len(store.load_weather("kolkata")[1]) == 9


def test_a_long_history_is_downloaded_window_by_window_and_every_window_is_saved(tmp_path):
    cfg, store = (
        make_config(history_start="2026-11-01", weather={"chunk_days": 10}),
        Store(tmp_path),
    )
    meteo = StubMeteo()
    days = ingest.sync_weather(cfg, meteo, store, cfg.city("kolkata"), NOW)
    assert [(a.day, b.day) for a, b in meteo.calls] == [(1, 10), (11, 20), (21, 27)]
    assert days == 27 and len(store.load_weather("kolkata")[1]) == 27


def test_the_weather_archive_starts_at_its_own_date_but_never_before_the_history_start(tmp_path):
    later = make_config(
        history_start="2026-11-01", weather={"chunk_days": 10, "history_start": "2026-11-15"}
    )
    meteo = StubMeteo()
    ingest.sync_weather(later, meteo, Store(tmp_path / "a"), later.city("kolkata"), NOW)
    assert meteo.calls[0][0] == pd.Timestamp("2026-11-15")

    earlier = make_config(
        history_start="2026-11-01", weather={"chunk_days": 10, "history_start": "2026-10-01"}
    )
    meteo = StubMeteo()
    ingest.sync_weather(earlier, meteo, Store(tmp_path / "b"), earlier.city("kolkata"), NOW)
    assert meteo.calls[0][0] == pd.Timestamp("2026-11-01")


def test_the_log_shows_which_windows_and_sensors_are_done(tmp_path, caplog):
    cfg, store = (
        make_config(history_start="2026-11-01", weather={"chunk_days": 10}),
        Store(tmp_path),
    )
    with caplog.at_level("INFO", logger="airwatch.ingest"):
        ingest.sync_weather(cfg, StubMeteo(), store, cfg.city("kolkata"), NOW)
    lines = [r.getMessage() for r in caplog.records]
    assert any(line.startswith("kolkata: weather 2026-11-01 to 2026-11-10 saved") for line in lines)
    assert any(line.startswith("kolkata: weather 2026-11-21 to 2026-11-27 saved") for line in lines)


def test_a_timeout_half_way_keeps_the_windows_already_saved_and_the_next_run_resumes(tmp_path):
    cfg, store = (
        make_config(history_start="2026-11-01", weather={"chunk_days": 10}),
        Store(tmp_path),
    )
    broken = StubMeteo(fail_on_call=3)
    with pytest.raises(ApiError, match="Read timed out"):
        ingest.sync_weather(cfg, broken, store, cfg.city("kolkata"), NOW)
    assert len(store.load_weather("kolkata")[1]) == 20  # the first two windows were kept
    assert store.load_state()["weather"]["kolkata"] == "2026-11-20"

    meteo = StubMeteo()
    ingest.sync_weather(cfg, meteo, store, cfg.city("kolkata"), NOW)
    assert meteo.calls[0][0] == pd.Timestamp("2026-11-17")  # position minus the 3-day rewrite
    assert len(store.load_weather("kolkata")[1]) == 27


def test_cams_history_keeps_only_complete_past_days(tmp_path):
    store = Store(tmp_path)
    stored = ingest.sync_cams(
        StubMeteo(), store, make_config().city("delhi"), pd.Timestamp("2026-11-27 10:00")
    )
    cams = store.load_cams("delhi")
    assert stored == len(cams) == 7 and cams.index.max() == pd.Timestamp("2026-11-26")
    assert (cams == 40.0).all()
