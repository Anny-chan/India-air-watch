"""The public ledger: every forecast, written down before the outcome is known, then scored.

``ledger/forecasts.csv`` is append-only. A forecast, once written, is never edited or removed, and
git records when each line was added, so nobody (including the author) can quietly improve the
track record afterwards. ``ledger/outcomes.csv`` holds what was actually measured, added two days
after each day ends (late readings arrive meanwhile). Scoring is a join of the two files.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd

from . import metrics
from .config import Config
from .store import Store, write_csv
from .timeutil import as_ns, day, parse_days, parse_hours

FORECAST_COLUMNS = [
    "issue_date", "issued_at", "city", "lead", "target_date", "model", "calibrated",
    "weather_used", "p10_raw", "p50", "p90_raw", "p10", "p90", "band", "persistence",
    "climatology", "cams_raw", "cams_corrected", "features",
]  # fmt: skip
OUTCOME_COLUMNS = ["city", "date", "pm25", "n_hours"]
KEY = ["issue_date", "city", "lead"]


def forecasts_path(store: Store):
    return store.ledger / "forecasts.csv"


def outcomes_path(store: Store):
    return store.ledger / "outcomes.csv"


def load_forecasts(store: Store) -> pd.DataFrame:
    path = forecasts_path(store)
    if not path.exists():
        return _empty_forecasts()
    frame = pd.read_csv(path, dtype={"city": "string", "model": "string", "features": "string"})
    for column in ("issue_date", "target_date"):
        frame[column] = parse_days(frame[column])
    frame["issued_at"] = parse_hours(frame["issued_at"])
    for column in ("calibrated", "weather_used"):
        frame[column] = frame[column].astype(bool)
    return frame[FORECAST_COLUMNS]


def _empty_forecasts() -> pd.DataFrame:
    frame = pd.DataFrame({c: pd.Series(dtype="object") for c in FORECAST_COLUMNS})
    for column in ("issue_date", "target_date", "issued_at"):
        frame[column] = pd.Series(dtype="datetime64[ns]")
    return frame


def append_forecasts(store: Store, rows: pd.DataFrame) -> int:
    """Add forecasts whose (issue date, city, lead) is not in the ledger yet; return how many.

    An existing line is never changed: re-running a day leaves the first forecast of that day.
    """
    if rows.empty:
        return 0
    existing = load_forecasts(store)
    have = set(
        zip(existing["issue_date"], existing["city"].astype(str), existing["lead"], strict=True)
    )
    fresh = rows[
        [
            (d, c, k) not in have
            for d, c, k in zip(
                rows["issue_date"], rows["city"].astype(str), rows["lead"], strict=True
            )
        ]
    ]
    if fresh.empty:
        return 0
    combined = (
        pd.concat([existing, fresh[FORECAST_COLUMNS]], ignore_index=True)
        if len(existing)
        else fresh[FORECAST_COLUMNS]
    )
    out = combined.copy()
    for column in ("issue_date", "target_date"):
        out[column] = pd.DatetimeIndex(out[column]).strftime("%Y-%m-%d")
    out["issued_at"] = pd.DatetimeIndex(out["issued_at"]).strftime("%Y-%m-%d %H:%M")
    write_csv(out.sort_values(["issue_date", "city", "lead"], kind="stable"), forecasts_path(store))
    return len(fresh)


def features_json(values: dict[str, float]) -> str:
    """Compact JSON of the model inputs, so any forecast can be audited later."""
    clean = {
        k: (None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), 4))
        for k, v in values.items()
    }
    return json.dumps(clean, separators=(",", ":"), sort_keys=True)


# -- outcomes ---------------------------------------------------------------------------------


def load_outcomes(store: Store) -> pd.DataFrame:
    path = outcomes_path(store)
    if not path.exists():
        return pd.DataFrame(
            {
                "city": pd.Series(dtype="object"),
                "date": pd.Series(dtype="datetime64[ns]"),
                "pm25": pd.Series(dtype="float64"),
                "n_hours": pd.Series(dtype="int64"),
            }
        )
    frame = pd.read_csv(path, dtype={"city": "string"})
    frame["date"] = parse_days(frame["date"])
    return frame[OUTCOME_COLUMNS]


def update_outcomes(
    store: Store, city_daily: dict[str, pd.DataFrame], today: pd.Timestamp, finalize_after_days: int
) -> int:
    """Record the measured daily mean of every day old enough to be final; return how many."""
    cutoff = day(today) - pd.Timedelta(days=finalize_after_days)
    existing = load_outcomes(store)
    have = set(zip(existing["city"].astype(str), existing["date"], strict=True))
    new_rows = []
    for city, daily in city_daily.items():
        valid = daily[daily["pm25"].notna() & (daily.index <= cutoff)]
        for date, row in valid.iterrows():
            if (city, as_ns(pd.Timestamp(date))) not in have:
                new_rows.append(
                    {
                        "city": city,
                        "date": date,
                        "pm25": row["pm25"],
                        "n_hours": int(row["n_hours"]),
                    }
                )
    if not new_rows:
        return 0
    added = pd.DataFrame(new_rows)
    combined = pd.concat([existing, added], ignore_index=True) if len(existing) else added
    out = combined.sort_values(["date", "city"]).copy()
    out["date"] = pd.DatetimeIndex(out["date"]).strftime("%Y-%m-%d")
    write_csv(out, outcomes_path(store))
    return len(added)


# -- scoring ----------------------------------------------------------------------------------


def scored(store: Store) -> pd.DataFrame:
    """Every forecast whose outcome is known, with that outcome in the column ``y``."""
    forecasts, outcomes = load_forecasts(store), load_outcomes(store)
    if forecasts.empty or outcomes.empty:
        return forecasts.assign(y=pd.Series(dtype="float64")).iloc[0:0]
    merged = forecasts.merge(
        outcomes.rename(columns={"date": "target_date", "pm25": "y"})[["city", "target_date", "y"]],
        on=["city", "target_date"],
        how="inner",
    )
    return merged.sort_values(["target_date", "city", "lead"]).reset_index(drop=True)


def scorecard(scored_frame: pd.DataFrame, cfg: Config) -> dict[str, Any]:
    """The live track record per city and lead: only forecasts issued before their outcome."""
    result: dict[str, Any] = {}
    for (city, lead), group in scored_frame.groupby(["city", "lead"], sort=True):
        y = group["y"].to_numpy()
        entry: dict[str, Any] = {"n": int(len(group))}
        entry["first_target"] = str(group["target_date"].min().date())
        entry["last_target"] = str(group["target_date"].max().date())
        models = {
            "model": group["p50"],
            "persistence": group["persistence"],
            "climatology": group["climatology"],
            "cams_raw": group["cams_raw"],
            "cams_corrected": group["cams_corrected"],
        }
        entry["models"] = {}
        for name, predicted in models.items():
            ok = predicted.notna().to_numpy()
            if ok.sum() == 0:
                continue
            entry["models"][name] = {
                "n": int(ok.sum()),
                "mae": metrics.mae(y[ok], predicted.to_numpy()[ok]),
                "rmse": metrics.rmse(y[ok], predicted.to_numpy()[ok]),
            }
        persistence_ok = group["persistence"].notna().to_numpy()
        if persistence_ok.sum() >= 1:
            entry["mae_model_on_persistence_days"] = metrics.mae(
                y[persistence_ok], group["p50"].to_numpy()[persistence_ok]
            )
            entry["skill_vs_persistence"] = metrics.skill(
                entry["mae_model_on_persistence_days"],
                metrics.mae(y[persistence_ok], group["persistence"].to_numpy()[persistence_ok]),
            )
        entry["interval_coverage"] = float(np.mean((y >= group["p10"]) & (y <= group["p90"])))
        entry["band"] = metrics.band_stats(y, group["p50"].to_numpy())
        result.setdefault(str(city), {})[str(int(lead))] = entry
    return metrics.jsonable(result)


# -- advisories -------------------------------------------------------------------------------

ADVISORY_COLUMNS = ["issue_date", "city", "lang", "source", "text"]


def advisories_path(store: Store):
    return store.ledger / "advisories.csv"


def load_advisories(store: Store) -> pd.DataFrame:
    path = advisories_path(store)
    if not path.exists():
        frame = pd.DataFrame({c: pd.Series(dtype="object") for c in ADVISORY_COLUMNS})
        frame["issue_date"] = pd.Series(dtype="datetime64[ns]")
        return frame
    frame = pd.read_csv(path, dtype={c: "string" for c in ADVISORY_COLUMNS if c != "issue_date"})
    frame["issue_date"] = parse_days(frame["issue_date"])
    return frame[ADVISORY_COLUMNS]


def append_advisories(store: Store, rows: pd.DataFrame) -> int:
    """Add the advisory texts that were published; an existing (day, city, language) is kept."""
    if rows.empty:
        return 0
    existing = load_advisories(store)
    have = set(
        zip(
            existing["issue_date"],
            existing["city"].astype(str),
            existing["lang"].astype(str),
            strict=True,
        )
    )
    keep = [
        (d, c, k) not in have
        for d, c, k in zip(
            rows["issue_date"], rows["city"].astype(str), rows["lang"].astype(str), strict=True
        )
    ]
    fresh = rows[keep]
    if fresh.empty:
        return 0
    combined = (
        pd.concat([existing, fresh[ADVISORY_COLUMNS]], ignore_index=True)
        if len(existing)
        else fresh[ADVISORY_COLUMNS]
    )
    out = combined.copy()
    out["issue_date"] = pd.DatetimeIndex(out["issue_date"]).strftime("%Y-%m-%d")
    write_csv(
        out.sort_values(["issue_date", "city", "lang"], kind="stable"), advisories_path(store)
    )
    return len(fresh)
