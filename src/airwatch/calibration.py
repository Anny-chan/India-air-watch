"""Making the forecast ranges honest (conformalized quantile regression).

A model trained to predict the 10th and 90th percentile does not automatically contain the truth
80 % of the time on new data: it was fitted on the past. The fix used here is simple. Look at how
far recent *out-of-sample* outcomes fell outside the predicted range, take the 80th percentile of
those misses, and widen (or narrow) every range by that amount. This is "split conformal"
calibration for quantile regression (Romano, Patterson and Candès, 2019).

It works on log(1 + PM2.5), so a widening is multiplicative: a range at 200 µg/m³ grows more in
absolute terms than a range at 20 µg/m³.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_SCORES = 30


def conformity_scores(y, low, high) -> np.ndarray:
    """How far the outcome was outside [low, high] (negative: inside by that much), in log units."""
    log_y, log_low, log_high = np.log1p(y), np.log1p(low), np.log1p(high)
    return np.maximum(log_low - log_y, log_y - log_high)


def conformal_offset(
    scores: np.ndarray, alpha: float, min_scores: int = MIN_SCORES
) -> float | None:
    """The amount to widen the range by, or None if there are too few past outcomes to say."""
    scores = np.asarray(scores, dtype="float64")
    scores = scores[~np.isnan(scores)]
    n = len(scores)
    if n < min_scores:
        return None
    rank = int(np.ceil((n + 1) * (1 - alpha)))
    ordered = np.sort(scores)
    return float(ordered[min(rank, n) - 1])


def widen(low, median, high, offset: float | None):
    """Apply the offset to a range, keeping low <= median <= high and low >= 0."""
    low, median, high = (np.asarray(v, dtype="float64") for v in (low, median, high))
    if offset is None:
        return low, high
    new_low = np.clip(np.expm1(np.log1p(low) - offset), 0.0, None)
    new_high = np.expm1(np.log1p(high) + offset)
    return np.minimum(new_low, median), np.maximum(new_high, median)


def online_calibrated_range(
    frame: pd.DataFrame, alpha: float, window: int, min_scores: int = MIN_SCORES
) -> tuple[np.ndarray, np.ndarray]:
    """Calibrated ranges for a backtest, using only outcomes that were known at each issue date.

    ``frame`` needs the columns issue_date, target_date, y, low, median, high and must be sorted
    by issue date. For each row the offset comes from the ``window`` most recent rows whose target
    day is before that row's issue date; early rows without enough history keep the raw range.
    """
    n = len(frame)
    low, median, high = (frame[c].to_numpy(dtype="float64") for c in ("low", "median", "high"))
    scores = conformity_scores(frame["y"].to_numpy(dtype="float64"), low, high)
    issue = frame["issue_date"].to_numpy()
    target = frame["target_date"].to_numpy()
    new_low, new_high = low.copy(), high.copy()
    for i in range(n):
        known = np.flatnonzero((target < issue[i]) & ~np.isnan(scores))
        offset = conformal_offset(scores[known[-window:]], alpha, min_scores)
        if offset is not None:
            lo, hi = widen(low[i : i + 1], median[i : i + 1], high[i : i + 1], offset)
            new_low[i], new_high[i] = lo[0], hi[0]
    return new_low, new_high
