"""Rolling-origin backtest: replay the past as if the forecasts had been made day by day.

For each period of ``refit_every_days`` days (a *fold*):

1. train only on rows whose outcome was already known on the first morning of the fold;
2. forecast every day in the fold with those models;
3. move on to the next fold, whose training set grows by one period.

"Known on the first morning" is the embargo that prevents leakage: a training row whose target day
is on or after the fold's first issue day is excluded, even though its features would be fine.

Everything is compared with the same simple rivals (persistence, climatology, a linear model) and
the model is also run without weather inputs, to measure what the weather forecasts add.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from .calibration import online_calibrated_range
from .config import Config
from .features import FEATURES_ALL, FEATURES_NO_WEATHER, usable_rows
from .metrics import evaluate_predictions
from .models import Climatology, QuantileForecaster, RidgeForecaster

log = logging.getLogger(__name__)

PREDICTION_COLUMNS = [
    "fold", "issue_date", "target_date", "y", "persistence", "climatology", "ridge",
    "gbm_p10", "gbm_p50", "gbm_p90", "gbm_cal_low", "gbm_cal_high", "nowx_p50",
]  # fmt: skip


def training_rows(table: pd.DataFrame, first_issue: pd.Timestamp, *, with_weather: bool = True):
    """Rows whose outcome was known on the morning of ``first_issue`` (the embargo)."""
    usable = usable_rows(table, with_weather=with_weather)
    return table[usable & (table["target_date"] < first_issue)]


def run_backtest(table: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Out-of-sample forecasts for every day that can be tested, from a table built by
    :func:`airwatch.features.build_table` for one city and one lead."""
    usable = table[usable_rows(table, with_weather=True)]
    empty = pd.DataFrame(columns=PREDICTION_COLUMNS)
    if usable.empty:
        return empty
    refit = pd.Timedelta(days=cfg.backtest.refit_every_days)
    first_test = usable["target_date"].min() + pd.Timedelta(days=cfg.backtest.min_train_days)
    last_issue = usable.index.max()

    folds = []
    start = first_test
    while start <= last_issue:
        train = training_rows(table, start)
        test = usable[(usable.index >= start) & (usable.index < start + refit)]
        if len(train) >= cfg.model.min_train_rows and len(test):
            folds.append(_forecast_fold(train, test, start, cfg))
        start += refit
    if not folds:
        return empty

    out = pd.concat(folds).sort_index()
    ranges = pd.DataFrame(
        {
            "issue_date": out.index.to_numpy(),
            "target_date": out["target_date"].to_numpy(),
            "y": out["y"].to_numpy(),
            "low": out["gbm_p10"].to_numpy(),
            "median": out["gbm_p50"].to_numpy(),
            "high": out["gbm_p90"].to_numpy(),
        }
    )
    out["gbm_cal_low"], out["gbm_cal_high"] = online_calibrated_range(
        ranges, alpha=cfg.backtest.interval_alpha, window=cfg.backtest.calibration_window
    )
    return out.reset_index()[PREDICTION_COLUMNS]


def _forecast_fold(train: pd.DataFrame, test: pd.DataFrame, start: pd.Timestamp, cfg: Config):
    with_weather = QuantileForecaster(FEATURES_ALL, cfg.model).fit(train).predict(test)
    without_weather = QuantileForecaster(FEATURES_NO_WEATHER, cfg.model).fit(train).predict(test)
    ridge = RidgeForecaster(FEATURES_ALL).fit(train).predict(test)
    climatology = Climatology().fit(train["target_date"], train["y"]).predict(test["target_date"])
    return pd.DataFrame(
        {
            "fold": start,
            "target_date": test["target_date"],
            "y": test["y"],
            "persistence": test["pm_lag1"],
            "climatology": climatology,
            "ridge": ridge,
            "gbm_p10": with_weather["p10"],
            "gbm_p50": with_weather["p50"],
            "gbm_p90": with_weather["p90"],
            "nowx_p50": without_weather["p50"],
        },
        index=test.index,
    ).rename_axis("issue_date")


def summarise(predictions: pd.DataFrame, cfg: Config) -> dict[str, Any]:
    return evaluate_predictions(
        predictions,
        thresholds=cfg.alerts.thresholds,
        alpha=cfg.backtest.interval_alpha,
        block=cfg.backtest.bootstrap_block_days,
        samples=cfg.backtest.bootstrap_samples,
    )
