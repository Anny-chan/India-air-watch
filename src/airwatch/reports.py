"""Reading and writing the generated reports under ``reports/``.

* ``reports/backtest/predictions.csv``  every out-of-sample backtest forecast (city, lead, day);
* ``reports/backtest/summary.json``     the headline numbers computed from it;
* ``reports/status.json``               the health checks of the latest run;
* ``reports/latest.json``               today's forecasts and advisories, for the dashboard.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .backtest import PREDICTION_COLUMNS
from .config import Config
from .store import Store, read_json, write_csv, write_json
from .timeutil import HOUR_FORMAT, as_ns, parse_days, parse_hours

BACKTEST_COLUMNS = ["city", "lead", *PREDICTION_COLUMNS]
DATE_COLUMNS = ("fold", "issue_date", "target_date")


def backtest_dir(store: Store) -> Path:
    return store.reports / "backtest"


def save_backtest(
    store: Store, predictions: pd.DataFrame, cities: dict[str, Any], cfg: Config, now: pd.Timestamp
) -> None:
    out = predictions[BACKTEST_COLUMNS].copy()
    for column in DATE_COLUMNS:
        out[column] = pd.DatetimeIndex(out[column]).strftime("%Y-%m-%d")
    write_csv(
        out.sort_values(["city", "lead", "issue_date"]), backtest_dir(store) / "predictions.csv"
    )
    write_json(
        {
            "generated_at": now.strftime(HOUR_FORMAT),
            "settings": {
                "leads": list(cfg.model.leads),
                "quantiles": list(cfg.model.quantiles),
                "min_train_days": cfg.backtest.min_train_days,
                "refit_every_days": cfg.backtest.refit_every_days,
                "calibration_window": cfg.backtest.calibration_window,
                "interval_alpha": cfg.backtest.interval_alpha,
                "alert_thresholds": list(cfg.alerts.thresholds),
                "history_start": cfg.history_start,
            },
            "cities": cities,
        },
        backtest_dir(store) / "summary.json",
    )


def load_backtest_predictions(store: Store) -> pd.DataFrame | None:
    path = backtest_dir(store) / "predictions.csv"
    if not path.exists():
        return None
    frame = pd.read_csv(path, dtype={"city": "string"})
    for column in DATE_COLUMNS:
        frame[column] = parse_days(frame[column])
    frame["lead"] = frame["lead"].astype("int64")
    return frame


def load_backtest_summary(store: Store) -> dict[str, Any] | None:
    return read_json(backtest_dir(store) / "summary.json")


def backtest_is_due(store: Store, now: pd.Timestamp, max_age_days: int = 7) -> bool:
    summary = load_backtest_summary(store)
    if not summary or "generated_at" not in summary:
        return True
    age = as_ns(pd.Timestamp(now)) - parse_hours(pd.Series([summary["generated_at"]])).iloc[0]
    return bool(age >= pd.Timedelta(days=max_age_days))


def save_status(store: Store, status: dict[str, Any]) -> None:
    write_json(status, store.reports / "status.json")


def load_status(store: Store) -> dict[str, Any] | None:
    return read_json(store.reports / "status.json")


def save_latest(store: Store, latest: dict[str, Any]) -> None:
    write_json(latest, store.reports / "latest.json")


def load_latest(store: Store) -> dict[str, Any] | None:
    return read_json(store.reports / "latest.json")
