"""How good are the forecasts? Plain, well-tested measures, with honest uncertainty.

* MAE / RMSE / bias in µg/m³ (MAE is the typical miss; RMSE punishes big misses more).
* Skill vs persistence: 1 - MAE(model) / MAE(persistence). 0 means no better than "tomorrow equals
  today"; 0.3 means 30 % smaller typical error. Its confidence interval comes from a block
  bootstrap (resampling runs of consecutive days), because the errors of neighbouring days are
  not independent and an ordinary bootstrap would claim too much certainty.
* Coverage of the 80 % range: how often the outcome fell inside it (it should be near 80 %).
* Alert quality: precision, recall and F1 for "the daily mean exceeds a threshold".
* Band accuracy: how often the CPCB air-quality band was right, or off by one band at most.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from . import naqi


def mae(y, pred) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(pred))))


def rmse(y, pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(pred)) ** 2)))


def bias(y, pred) -> float:
    """Average of (forecast - outcome): positive means the forecasts run too high."""
    return float(np.mean(np.asarray(pred) - np.asarray(y)))


def skill(error_model: float, error_reference: float) -> float:
    return float("nan") if error_reference == 0 else 1.0 - error_model / error_reference


def block_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    statistic: Callable[[np.ndarray, np.ndarray], np.ndarray],
    *,
    block: int,
    samples: int,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile interval of ``statistic(a, b)`` when runs of ``block`` days are resampled.

    ``a`` and ``b`` are paired (for example the absolute errors of two models on the same days).
    ``statistic`` receives arrays of shape (samples, n) and returns one value per sample.
    """
    a, b = np.asarray(a, dtype="float64"), np.asarray(b, dtype="float64")
    n = len(a)
    if n < 2:
        return float("nan"), float("nan")
    block = max(1, min(block, n))
    blocks = math.ceil(n / block)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(samples, blocks))
    index = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(samples, -1)[:, :n]
    with np.errstate(divide="ignore", invalid="ignore"):
        values = statistic(a[index], b[index])
    values = values[np.isfinite(values)]
    if not len(values):
        return float("nan"), float("nan")
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)


def interval_stats(y, low, high) -> dict[str, float]:
    y, low, high = (np.asarray(v, dtype="float64") for v in (y, low, high))
    return {
        "coverage": float(np.mean((y >= low) & (y <= high))),
        "mean_width": float(np.mean(high - low)),
    }


def alert_stats(y, pred, threshold: float) -> dict[str, Any]:
    """Confusion counts and scores for 'the mean exceeds ``threshold``'."""
    actual = np.asarray(y, dtype="float64") > threshold
    flagged = np.asarray(pred, dtype="float64") > threshold
    tp = int(np.sum(actual & flagged))
    fp = int(np.sum(~actual & flagged))
    fn = int(np.sum(actual & ~flagged))
    tn = int(np.sum(~actual & ~flagged))
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    denominator = 2 * tp + fp + fn
    f1 = 2 * tp / denominator if denominator else float("nan")
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1,
    }  # fmt: skip


def band_stats(y, pred) -> dict[str, float]:
    gap = np.abs(naqi.band_indices(y) - naqi.band_indices(pred))
    return {"exact": float(np.mean(gap == 0)), "within_one": float(np.mean(gap <= 1))}


MODELS = {
    "persistence": "persistence",
    "climatology": "climatology",
    "ridge": "ridge",
    "gbm": "gbm_p50",
    "gbm_noweather": "nowx_p50",
}


def evaluate_predictions(
    predictions: pd.DataFrame,
    *,
    thresholds: tuple[float, ...],
    alpha: float,
    block: int,
    samples: int,
) -> dict[str, Any]:
    """All the headline numbers for one city and lead, from the backtest's predictions table."""
    needed = ["y", *MODELS.values()]
    data = predictions.dropna(subset=needed)
    if data.empty:
        return {"n": 0}
    y = data["y"].to_numpy()
    point = {name: data[column].to_numpy() for name, column in MODELS.items()}
    errors = {name: np.abs(y - p) for name, p in point.items()}

    def lower_is_better_skill(a, b):
        return 1.0 - a.mean(axis=1) / b.mean(axis=1)

    result: dict[str, Any] = {
        "n": int(len(data)),
        "first_target": str(pd.Timestamp(data["target_date"].min()).date()),
        "last_target": str(pd.Timestamp(data["target_date"].max()).date()),
        "models": {
            name: {"mae": mae(y, p), "rmse": rmse(y, p), "bias": bias(y, p)}
            for name, p in point.items()
        },
        "skill_vs_persistence": {},
    }
    for name in ("climatology", "ridge", "gbm", "gbm_noweather"):
        low, high = block_bootstrap_ci(
            errors[name], errors["persistence"], lower_is_better_skill, block=block, samples=samples
        )
        result["skill_vs_persistence"][name] = {
            "value": skill(result["models"][name]["mae"], result["models"]["persistence"]["mae"]),
            "ci_low": low,
            "ci_high": high,
        }
    gain_low, gain_high = block_bootstrap_ci(
        errors["gbm"],
        errors["gbm_noweather"],
        lambda a, b: b.mean(axis=1) - a.mean(axis=1),
        block=block,
        samples=samples,
    )
    result["weather_gain"] = {
        "mae_reduction": result["models"]["gbm_noweather"]["mae"] - result["models"]["gbm"]["mae"],
        "ci_low": gain_low,
        "ci_high": gain_high,
    }

    raw = interval_stats(y, data["gbm_p10"], data["gbm_p90"])
    calibrated = interval_stats(y, data["gbm_cal_low"], data["gbm_cal_high"])
    result["interval"] = {
        "nominal": 1 - alpha,
        "coverage_raw": raw["coverage"],
        "coverage_calibrated": calibrated["coverage"],
        "width_raw": raw["mean_width"],
        "width_calibrated": calibrated["mean_width"],
    }
    result["bands"] = {name: band_stats(y, point[name]) for name in ("persistence", "gbm")}
    result["alerts"] = {
        str(int(t) if float(t).is_integer() else t): {
            "n_positive": int(np.sum(y > t)),
            "gbm": alert_stats(y, point["gbm"], t),
            "persistence": alert_stats(y, point["persistence"], t),
        }
        for t in thresholds
    }
    return result


def jsonable(value: Any) -> Any:
    """Make nested results safe for JSON: NaN and infinity become null, numpy numbers plain."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return None if math.isnan(number) or math.isinf(number) else round(number, 4)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value
