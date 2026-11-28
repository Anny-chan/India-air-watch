"""Configuration, read from config.yaml and checked when it is loaded, so a typo fails at the
start of a run with a clear message instead of halfway through it."""

from __future__ import annotations

import dataclasses
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from .timeutil import day

# The weather variables the feature code knows how to summarise into a day.
SUPPORTED_WEATHER_VARIABLES = (
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "surface_pressure",
    "wind_speed_10m",
    "wind_direction_10m",
    "cloud_cover",
)
SUPPORTED_LANGUAGES = ("en", "bn", "hi")


class ConfigError(ValueError):
    """The configuration file is wrong; the message says where and why."""


def _require(condition: bool, where: str, message: str) -> None:
    if not condition:
        raise ConfigError(f"{where}: {message}")


def _build(cls, data: dict[str, Any] | None, where: str):
    """Create a settings object from a dict, rejecting settings it does not know about."""
    data = dict(data or {})
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - known)
    _require(not unknown, where, f"unknown setting(s) {unknown}; known settings: {sorted(known)}")
    values = {k: tuple(v) if isinstance(v, list) else v for k, v in data.items()}
    try:
        return cls(**values)
    except TypeError as error:
        raise ConfigError(f"{where}: {error}") from error


@dataclass(frozen=True)
class City:
    id: str
    name: str
    lat: float
    lon: float
    radius_m: int = 20000
    min_stations: int = 2
    name_bn: str = ""
    name_hi: str = ""

    def __post_init__(self) -> None:
        where = f"cities[{self.id}]"
        _require(
            re.fullmatch(r"[a-z0-9_-]+", self.id) is not None, where, "id must be a-z, 0-9, - or _"
        )
        _require(-90 <= self.lat <= 90 and -180 <= self.lon <= 180, where, "lat/lon out of range")
        _require(0 < self.radius_m <= 25000, where, "radius_m must be 1..25000 (OpenAQ's maximum)")
        _require(self.min_stations >= 1, where, "min_stations must be at least 1")

    def local_name(self, language: str) -> str:
        return {"bn": self.name_bn, "hi": self.name_hi}.get(language) or self.name


@dataclass(frozen=True)
class OpenAQConfig:
    base_url: str = "https://api.openaq.org/v3"
    monitor_only: bool = True
    requests_per_minute: int = 50
    requests_per_hour: int = 1800
    chunk_days: int = 40
    overlap_hours: int = 168
    stations_refresh_days: int = 7

    def __post_init__(self) -> None:
        where = "openaq"
        _require(self.requests_per_minute >= 1, where, "requests_per_minute must be positive")
        _require(self.requests_per_hour >= self.requests_per_minute, where, "hourly < per-minute")
        _require(
            1 <= self.chunk_days <= 41, where, "chunk_days must be 1..41 (1,000 hourly values)"
        )
        _require(self.overlap_hours >= 24, where, "overlap_hours should be at least 24")


@dataclass(frozen=True)
class QCConfig:
    max_pm25: float = 1000.0
    flatline_hours: int = 12
    min_hours_per_day: int = 18

    def __post_init__(self) -> None:
        _require(self.max_pm25 > 0, "qc", "max_pm25 must be positive")
        _require(self.flatline_hours >= 3, "qc", "flatline_hours must be at least 3")
        _require(1 <= self.min_hours_per_day <= 24, "qc", "min_hours_per_day must be 1..24")


@dataclass(frozen=True)
class WeatherConfig:
    base_url: str = "https://api.open-meteo.com/v1/forecast"
    previous_runs_url: str = "https://previous-runs-api.open-meteo.com/v1/forecast"
    air_quality_url: str = "https://air-quality-api.open-meteo.com/v1/air-quality"
    variables: tuple[str, ...] = SUPPORTED_WEATHER_VARIABLES
    previous_days: tuple[int, ...] = (1, 2, 3)
    chunk_days: int = 30
    # First day of the weather archive to download; None means the history start. Weather is only
    # ever looked up for days that have a PM2.5 value, so earlier days would be downloaded for
    # nothing.
    history_start: str | None = None

    def __post_init__(self) -> None:
        if self.history_start is not None:
            try:
                day(self.history_start)
            except (ValueError, TypeError) as error:
                raise ConfigError(
                    f"weather.history_start must be a YYYY-MM-DD date: {error}"
                ) from error
        bad = sorted(set(self.variables) - set(SUPPORTED_WEATHER_VARIABLES))
        _require(
            not bad, "weather", f"unsupported variable(s) {bad}; use {SUPPORTED_WEATHER_VARIABLES}"
        )
        _require(all(1 <= n <= 7 for n in self.previous_days), "weather", "previous_days: 1..7")
        _require(self.chunk_days >= 7, "weather", "chunk_days must be at least 7")


@dataclass(frozen=True)
class CamsConfig:
    bias_window_days: int = 28
    bias_ratio_bounds: tuple[float, float] = (0.5, 8.0)

    def __post_init__(self) -> None:
        low, high = self.bias_ratio_bounds
        _require(
            0 < low < high, "cams", "bias_ratio_bounds must be (low, high) with 0 < low < high"
        )


@dataclass(frozen=True)
class ModelConfig:
    leads: tuple[int, ...] = (0, 1, 2)
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)
    max_iter: int = 200
    learning_rate: float = 0.05
    max_leaf_nodes: int = 15
    min_samples_leaf: int = 20
    l2_regularization: float = 1.0
    min_train_rows: int = 250
    issue_after_hour: int = 6

    def __post_init__(self) -> None:
        _require(
            len(self.leads) > 0 and all(0 <= k <= 6 for k in self.leads), "model", "leads: 0..6"
        )
        q = self.quantiles
        _require(
            len(q) == 3 and list(q) == sorted(q) and 0 < q[0] < q[1] < q[2] < 1,
            "model",
            "quantiles must be three increasing values in (0, 1)",
        )
        _require(q[1] == 0.5, "model", "the middle quantile must be 0.5 (the point forecast)")
        _require(0 <= self.issue_after_hour <= 23, "model", "issue_after_hour must be 0..23")


@dataclass(frozen=True)
class BacktestConfig:
    min_train_days: int = 365
    refit_every_days: int = 30
    bootstrap_block_days: int = 7
    bootstrap_samples: int = 2000
    calibration_window: int = 180
    interval_alpha: float = 0.2

    def __post_init__(self) -> None:
        _require(self.refit_every_days >= 1, "backtest", "refit_every_days must be positive")
        _require(0 < self.interval_alpha < 1, "backtest", "interval_alpha must be in (0, 1)")
        _require(
            self.bootstrap_block_days >= 1, "backtest", "bootstrap_block_days must be positive"
        )


@dataclass(frozen=True)
class AlertConfig:
    thresholds: tuple[float, ...] = (60.0, 90.0)

    def __post_init__(self) -> None:
        t = self.thresholds
        _require(
            len(t) > 0 and all(x > 0 for x in t) and list(t) == sorted(t),
            "alerts",
            "thresholds must be positive and increasing",
        )


@dataclass(frozen=True)
class OutcomeConfig:
    finalize_after_days: int = 2

    def __post_init__(self) -> None:
        _require(self.finalize_after_days >= 1, "outcomes", "finalize_after_days must be positive")


@dataclass(frozen=True)
class AdvisoryConfig:
    languages: tuple[str, ...] = SUPPORTED_LANGUAGES

    def __post_init__(self) -> None:
        bad = sorted(set(self.languages) - set(SUPPORTED_LANGUAGES))
        _require(not bad, "advisory", f"unsupported language(s) {bad}; use {SUPPORTED_LANGUAGES}")
        _require("en" in self.languages, "advisory", "'en' must stay: it is the fallback language")


@dataclass(frozen=True)
class Config:
    cities: tuple[City, ...]
    history_start: str = "2024-01-01"
    diwali_dates: tuple[str, ...] = ()
    openaq: OpenAQConfig = field(default_factory=OpenAQConfig)
    qc: QCConfig = field(default_factory=QCConfig)
    weather: WeatherConfig = field(default_factory=WeatherConfig)
    cams: CamsConfig = field(default_factory=CamsConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    alerts: AlertConfig = field(default_factory=AlertConfig)
    outcomes: OutcomeConfig = field(default_factory=OutcomeConfig)
    advisory: AdvisoryConfig = field(default_factory=AdvisoryConfig)

    def __post_init__(self) -> None:
        _require(len(self.cities) > 0, "cities", "at least one city is needed")
        ids = [c.id for c in self.cities]
        _require(len(set(ids)) == len(ids), "cities", f"duplicate city ids in {ids}")
        try:
            day(self.history_start)
            [day(d) for d in self.diwali_dates]
        except (ValueError, TypeError) as error:
            raise ConfigError(
                f"history_start / diwali_dates must be YYYY-MM-DD dates: {error}"
            ) from error
        missing = sorted({k + 1 for k in self.model.leads} - set(self.weather.previous_days))
        _require(
            not missing,
            "weather.previous_days",
            f"a lead of k days needs the forecast made (k+1)*24 hours ahead; missing {missing}",
        )
        low, high = self.model.quantiles[0], self.model.quantiles[-1]
        _require(
            abs((high - low) - (1 - self.backtest.interval_alpha)) < 1e-9,
            "backtest",
            "interval_alpha must match the outer quantiles: 0.1/0.9 gives alpha 0.2",
        )

    @property
    def start(self) -> pd.Timestamp:
        return day(self.history_start)

    @property
    def diwali_days(self) -> list[pd.Timestamp]:
        return [day(d) for d in self.diwali_dates]

    def city(self, city_id: str) -> City:
        for city in self.cities:
            if city.id == city_id:
                return city
        raise ConfigError(f"unknown city {city_id!r}; configured: {[c.id for c in self.cities]}")


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    """Read the configuration file (default: ``config.yaml`` or ``$AIRWATCH_CONFIG``)."""
    path = Path(path or os.environ.get("AIRWATCH_CONFIG", "config.yaml"))
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except FileNotFoundError as error:
        raise ConfigError(f"configuration file not found: {path}") from error
    except yaml.YAMLError as error:
        raise ConfigError(f"{path} is not valid YAML: {error}") from error
    return config_from_dict(raw)


def config_from_dict(raw: dict[str, Any]) -> Config:
    raw = dict(raw)
    cities = tuple(_build(City, c, f"cities[{i}]") for i, c in enumerate(raw.pop("cities", [])))
    sections = {
        "openaq": OpenAQConfig,
        "qc": QCConfig,
        "weather": WeatherConfig,
        "cams": CamsConfig,
        "model": ModelConfig,
        "backtest": BacktestConfig,
        "alerts": AlertConfig,
        "outcomes": OutcomeConfig,
        "advisory": AdvisoryConfig,
    }
    parts = {name: _build(cls, raw.pop(name, None), name) for name, cls in sections.items()}
    top = {k: (tuple(v) if isinstance(v, list) else v) for k, v in raw.items()}
    known = {f.name for f in dataclasses.fields(Config)}
    unknown = sorted(set(top) - known)
    _require(not unknown, "config", f"unknown top-level setting(s) {unknown}")
    if "history_start" in top:
        top["history_start"] = str(top["history_start"])
    if "diwali_dates" in top:
        top["diwali_dates"] = tuple(str(d) for d in top["diwali_dates"])
    return Config(cities=cities, **parts, **top)
