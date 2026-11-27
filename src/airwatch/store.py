"""Reading and writing the project's files.

Everything is plain CSV or JSON so that the data in the repository can be read, diffed and
reviewed without special tools. Writes are atomic (a half-written file never replaces a good one)
and sorted, so a day's change to a file is a short, readable diff.

Layout (relative to the project root)::

    data/stations.csv                       PM2.5 stations found around each city
    data/state.json                         how far each sensor has been downloaded
    data/raw/openaq/<city>/<YYYY-MM>.csv    hourly station readings (hour, sensor_id, value)
    data/weather/<city>.csv                 daily weather forecast summaries, one row per (date, N)
    data/cams/<city>.csv                    CAMS model PM2.5, daily mean
    ledger/forecasts.csv                    every forecast ever issued (append-only)
    ledger/outcomes.csv                     the observed daily mean, once final
    ledger/advisories.csv                   every advisory text that was published
    reports/...                             backtest results, status, latest forecasts
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

from .openaq import STATION_COLUMNS
from .timeutil import HOUR_FORMAT, as_ns, day, format_hours, parse_days, parse_hours
from .weather import WX_FEATURES

RAW_COLUMNS = ["hour", "sensor_id", "value"]


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as file:
            file.write(text)
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    atomic_write_text(path, frame.to_csv(index=False, float_format="%.6g", lineterminator="\n"))


def write_json(data: Any, path: Path) -> None:
    atomic_write_text(path, json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


class Store:
    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = Path(root)

    # -- locations ---------------------------------------------------------------------------

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def ledger(self) -> Path:
        return self.root / "ledger"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def site(self) -> Path:
        return self.root / "site"

    def raw_path(self, city_id: str, month: str) -> Path:
        return self.data / "raw" / "openaq" / city_id / f"{month}.csv"

    # -- stations and ingestion state --------------------------------------------------------

    def load_stations(self) -> pd.DataFrame:
        path = self.data / "stations.csv"
        if not path.exists():
            return pd.DataFrame(columns=STATION_COLUMNS)
        frame = pd.read_csv(path, dtype={"city": "string", "name": "string", "provider": "string"})
        for column in ("first_hour", "last_hour"):
            frame[column] = as_ns(pd.to_datetime(frame[column]))
        return frame

    def save_stations(self, frame: pd.DataFrame) -> None:
        out = frame.copy()
        for column in ("first_hour", "last_hour"):
            out[column] = out[column].dt.strftime(HOUR_FORMAT)
        write_csv(out.sort_values(["city", "sensor_id"]), self.data / "stations.csv")

    def load_state(self) -> dict[str, Any]:
        return read_json(self.data / "state.json", default={}) or {}

    def save_state(self, state: dict[str, Any]) -> None:
        write_json(state, self.data / "state.json")

    # -- raw hourly station readings ---------------------------------------------------------

    def append_raw(self, city_id: str, readings: pd.DataFrame) -> int:
        """Merge readings (hour, sensor_id, value) into the monthly files; returns files changed.

        A reading that is already stored is replaced by the new one: providers correct values.
        """
        if readings.empty:
            return 0
        readings = readings[RAW_COLUMNS].copy()
        readings["sensor_id"] = readings["sensor_id"].astype("int64")
        months = readings["hour"].dt.strftime("%Y-%m")
        changed = 0
        for month, part in readings.groupby(months, sort=True):
            path = self.raw_path(city_id, str(month))
            merged = pd.concat([self._read_raw_file(path), part], ignore_index=True)
            merged = merged.drop_duplicates(["hour", "sensor_id"], keep="last")
            merged = merged.sort_values(["hour", "sensor_id"]).reset_index(drop=True)
            if path.exists() and merged.equals(self._read_raw_file(path)):
                continue
            out = merged.copy()
            out["hour"] = format_hours(out["hour"])
            write_csv(out, path)
            changed += 1
        return changed

    def load_raw(self, city_id: str, start=None, end=None) -> pd.DataFrame:
        """All stored readings of a city, optionally limited to hours in [start, end]."""
        folder = self.data / "raw" / "openaq" / city_id
        frames = (
            [self._read_raw_file(p) for p in sorted(folder.glob("*.csv"))]
            if folder.exists()
            else []
        )
        frames = [f for f in frames if not f.empty]
        if not frames:
            return self._empty_raw()
        raw = pd.concat(frames, ignore_index=True)
        if start is not None:
            raw = raw[raw["hour"] >= as_ns(pd.Timestamp(start))]
        if end is not None:
            raw = raw[raw["hour"] <= as_ns(pd.Timestamp(end))]
        return raw.reset_index(drop=True)

    @staticmethod
    def _empty_raw() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "hour": pd.Series(dtype="datetime64[ns]"),
                "sensor_id": pd.Series(dtype="int64"),
                "value": pd.Series(dtype="float64"),
            }
        )

    def _read_raw_file(self, path: Path) -> pd.DataFrame:
        if not path.exists():
            return self._empty_raw()
        frame = pd.read_csv(path, dtype={"sensor_id": "int64", "value": "float64"})
        frame["hour"] = parse_hours(frame["hour"])
        return frame[RAW_COLUMNS]

    # -- daily weather forecast summaries ----------------------------------------------------

    def weather_path(self, city_id: str) -> Path:
        return self.data / "weather" / f"{city_id}.csv"

    def save_weather(self, city_id: str, vintages: dict[int, pd.DataFrame]) -> None:
        """Merge daily summaries ({N: frame indexed by date}) into the city's weather file."""
        new = _stack_vintages(vintages)
        path = self.weather_path(city_id)
        if path.exists():
            old = _stack_vintages(self.load_weather(city_id))
            new = pd.concat([old, new], ignore_index=True)
        new = new.drop_duplicates(["date", "prev_day"], keep="last").sort_values(
            ["prev_day", "date"]
        )
        out = new.copy()
        out["date"] = out["date"].dt.strftime("%Y-%m-%d")
        write_csv(out, path)

    def load_weather(self, city_id: str) -> dict[int, pd.DataFrame]:
        path = self.weather_path(city_id)
        if not path.exists():
            return {}
        frame = pd.read_csv(path)
        frame["date"] = parse_days(frame["date"])
        return {
            int(n): part.drop(columns="prev_day").set_index("date").sort_index()
            for n, part in frame.groupby("prev_day")
        }

    # -- CAMS model values -------------------------------------------------------------------

    def cams_path(self, city_id: str) -> Path:
        return self.data / "cams" / f"{city_id}.csv"

    def save_cams(self, city_id: str, daily: pd.Series) -> None:
        new = daily.dropna().rename("pm25").rename_axis("date").reset_index()
        path = self.cams_path(city_id)
        if path.exists():
            new = pd.concat([self._read_cams(path).reset_index(), new], ignore_index=True)
        new = new.drop_duplicates("date", keep="last").sort_values("date")
        out = new.copy()
        out["date"] = out["date"].dt.strftime("%Y-%m-%d")
        write_csv(out, path)

    def load_cams(self, city_id: str) -> pd.Series:
        path = self.cams_path(city_id)
        if not path.exists():
            return pd.Series(dtype="float64", index=pd.DatetimeIndex([], dtype="datetime64[ns]"))
        return self._read_cams(path)

    @staticmethod
    def _read_cams(path: Path) -> pd.Series:
        frame = pd.read_csv(path)
        frame["date"] = parse_days(frame["date"])
        return frame.set_index("date")["pm25"].sort_index()


def _stack_vintages(vintages: dict[int, pd.DataFrame]) -> pd.DataFrame:
    parts = []
    for n, frame in vintages.items():
        part = frame.reindex(columns=WX_FEATURES).copy()
        part.index = as_ns(pd.DatetimeIndex(part.index))
        part = part.rename_axis("date").reset_index()
        part.insert(1, "prev_day", int(n))
        parts.append(part)
    if not parts:
        return pd.DataFrame(columns=["date", "prev_day", *WX_FEATURES])
    return pd.concat(parts, ignore_index=True)


def month_of(stamp: pd.Timestamp) -> str:
    return day(stamp).strftime("%Y-%m")
