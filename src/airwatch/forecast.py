"""The live forecast: what is expected today, tomorrow and the day after, issued this morning.

Each morning, for every city and every lead, a fresh model is trained on the days whose outcome is
already known (``target_date < issue_date``), used once, and its forecast is written to the ledger
before the outcome exists. Three guards keep it honest:

* readings from the issue day onward are hidden from the features;
* the training set is cut at the issue day (the embargo of the backtest, applied live);
* the forecast range is widened by what recent out-of-sample misses say it needs (conformal
  calibration), using only outcomes that were known that morning.

Training uses the weather forecast that was *archived* 24, 48 or 72 hours ahead, whereas the live
forecast uses today's newest run for the target day. The live inputs are therefore a little better
than what the model was trained on, which makes the forecast, if anything, conservative.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import naqi, qc
from .backtest import training_rows
from .calibration import conformal_offset, conformity_scores, widen
from .config import Config
from .dataset import CityData, lead_table
from .features import FEATURES_ALL, FEATURES_NO_WEATHER
from .ledger import FORECAST_COLUMNS, features_json
from .models import Climatology, QuantileForecaster
from .timeutil import as_ns, day, day_range
from .weather import WX_FEATURES, daily_weather_features

MODEL_NAME = "hgb-quantile"
MAX_STALE_DAYS = 3  # no forecast if the newest complete day of PM2.5 is older than this
CAMS_MIN_HOURS = 6  # CAMS is 3-hourly, so a day has 8 values
CAMS_MIN_DAYS = 7
HISTORY_COLUMNS = ["lead", "issue_date", "target_date", "y", "low", "median", "high"]


@dataclass
class CityForecast:
    city: str
    rows: pd.DataFrame
    notes: list[str] = field(default_factory=list)
    n_train: dict[int, int] = field(default_factory=dict)


def empty_rows() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in FORECAST_COLUMNS})


def live_weather_daily(hourly: pd.DataFrame | None) -> pd.DataFrame | None:
    """Daily weather features from the newest forecast (hourly frame), or None if unavailable."""
    if hourly is None or hourly.empty:
        return None
    daily = daily_weather_features(hourly)
    return daily if len(daily) else None


# -- calibration ------------------------------------------------------------------------------


def calibration_history(
    backtest: pd.DataFrame | None, live: pd.DataFrame | None, city: str
) -> pd.DataFrame:
    """Past out-of-sample forecast ranges and what happened, for one city (all leads).

    The backtest provides the long record; scored live forecasts then take over for any day both
    cover, because they are the real thing.
    """
    parts = []
    if backtest is not None and len(backtest):
        b = backtest[backtest["city"].astype(str) == city]
        if len(b):
            parts.append(
                pd.DataFrame(
                    {
                        "lead": b["lead"].to_numpy(),
                        "issue_date": b["issue_date"].to_numpy(),
                        "target_date": b["target_date"].to_numpy(),
                        "y": b["y"].to_numpy(),
                        "low": b["gbm_p10"].to_numpy(),
                        "median": b["gbm_p50"].to_numpy(),
                        "high": b["gbm_p90"].to_numpy(),
                    }
                )
            )
    if live is not None and len(live):
        s = live[live["city"].astype(str) == city]
        if len(s):
            parts.append(
                pd.DataFrame(
                    {
                        "lead": s["lead"].to_numpy(),
                        "issue_date": s["issue_date"].to_numpy(),
                        "target_date": s["target_date"].to_numpy(),
                        "y": s["y"].to_numpy(),
                        "low": s["p10_raw"].to_numpy(),
                        "median": s["p50"].to_numpy(),
                        "high": s["p90_raw"].to_numpy(),
                    }
                )
            )
    if not parts:
        return pd.DataFrame(
            {
                "lead": pd.Series(dtype="int64"),
                "issue_date": pd.Series(dtype="datetime64[ns]"),
                "target_date": pd.Series(dtype="datetime64[ns]"),
                "y": pd.Series(dtype="float64"),
                "low": pd.Series(dtype="float64"),
                "median": pd.Series(dtype="float64"),
                "high": pd.Series(dtype="float64"),
            }
        )
    combined = pd.concat(parts, ignore_index=True)
    combined = combined.drop_duplicates(["lead", "issue_date"], keep="last")
    return combined.sort_values(["lead", "issue_date"], kind="stable").reset_index(drop=True)


def calibration_offset(
    history: pd.DataFrame | None, lead: int, issue_date: pd.Timestamp, cfg: Config
) -> float | None:
    """How far to widen the range today (log units), or None if there is too little history."""
    if history is None or history.empty:
        return None
    rows = history[history["lead"] == lead]
    rows = rows[rows["target_date"] < issue_date].dropna(subset=["y", "low", "high"])
    recent = rows.sort_values("issue_date").tail(cfg.backtest.calibration_window)
    scores = conformity_scores(
        recent["y"].to_numpy(dtype="float64"),
        recent["low"].to_numpy(dtype="float64"),
        recent["high"].to_numpy(dtype="float64"),
    )
    return conformal_offset(scores, cfg.backtest.interval_alpha)


# -- the CAMS competitor ----------------------------------------------------------------------


def cams_bias_ratio(
    cfg: Config, observed: pd.Series, cams: pd.Series | None, issue_date: pd.Timestamp
) -> float | None:
    """Observed / CAMS over the last complete days: how much the global model runs too low.

    Used to correct the CAMS forecast; clipped to the configured bounds. None if the two series
    share too few days.
    """
    if cams is None or cams.empty:
        return None
    window = cfg.cams.bias_window_days
    days = day_range(issue_date - pd.Timedelta(days=window), issue_date - pd.Timedelta(days=1))
    both = pd.DataFrame({"obs": observed.reindex(days), "cams": cams.reindex(days)}).dropna()
    if len(both) < max(CAMS_MIN_DAYS, window // 2) or both["cams"].sum() <= 0:
        return None
    low, high = cfg.cams.bias_ratio_bounds
    return float(np.clip(both["obs"].sum() / both["cams"].sum(), low, high))


# -- the forecast -----------------------------------------------------------------------------


def forecast_city(
    cfg: Config,
    data: CityData,
    weather: dict[int, pd.DataFrame],
    issue_date: pd.Timestamp,
    now: pd.Timestamp,
    *,
    live_weather: pd.DataFrame | None = None,
    cams_history: pd.Series | None = None,
    cams_hourly: pd.Series | None = None,
    history: pd.DataFrame | None = None,
) -> CityForecast:
    """Ledger rows (one per lead) for one city, plus notes about anything that was not possible."""
    issue_date = day(issue_date)
    result = CityForecast(city=data.city.id, rows=empty_rows())

    known = data.daily["pm25"]
    known = known[known.index < issue_date].dropna()
    if known.empty:
        result.notes.append("no PM2.5 readings yet")
        return result
    stale = (issue_date - known.index.max()).days
    if stale > MAX_STALE_DAYS:
        result.notes.append(
            f"the newest complete day of PM2.5 is {known.index.max().date()}, {stale} days before "
            f"{issue_date.date()}; no forecast is issued from data that old"
        )
        return result

    ratio = cams_bias_ratio(cfg, known, cams_history, issue_date)
    cams_daily = (
        qc.daily_mean_of(cams_hourly, CAMS_MIN_HOURS)
        if cams_hourly is not None and len(cams_hourly)
        else None
    )
    issued_at = as_ns(pd.Timestamp(now).floor("min"))

    rows = []
    for lead in cfg.model.leads:
        row = _forecast_lead(
            cfg, data, weather, lead, issue_date, issued_at, result,
            live_weather=live_weather, cams_daily=cams_daily, cams_ratio=ratio, history=history,
        )  # fmt: skip
        if row is not None:
            rows.append(row)
    if rows:
        frame = pd.DataFrame(rows, columns=FORECAST_COLUMNS)
        for column in ("issue_date", "target_date", "issued_at"):
            frame[column] = as_ns(pd.to_datetime(frame[column]))
        result.rows = frame
    return result


def _forecast_lead(
    cfg: Config,
    data: CityData,
    weather: dict[int, pd.DataFrame],
    lead: int,
    issue_date: pd.Timestamp,
    issued_at: pd.Timestamp,
    result: CityForecast,
    *,
    live_weather: pd.DataFrame | None,
    cams_daily: pd.Series | None,
    cams_ratio: float | None,
    history: pd.DataFrame | None,
) -> dict | None:
    target = issue_date + pd.Timedelta(days=lead)
    table = lead_table(cfg, data, weather, lead, through=issue_date, before=issue_date)
    if table is None or issue_date not in table.index:
        result.notes.append(f"lead {lead}: no feature row for {issue_date.date()}")
        return None
    current = table.loc[[issue_date]].copy()

    live = None
    if live_weather is not None and target in live_weather.index:
        candidate = live_weather.loc[target, WX_FEATURES]
        if candidate[["t2m_mean", "wind_mean"]].notna().all():
            live = candidate
    with_weather = training_rows(table, issue_date, with_weather=True)
    use_weather = live is not None and len(with_weather) >= cfg.model.min_train_rows
    if live is None:
        result.notes.append(f"lead {lead}: no live weather forecast, using the model without it")
    elif not use_weather:
        result.notes.append(
            f"lead {lead}: only {len(with_weather)} days with archived weather, "
            "using the model without it"
        )
    train = with_weather if use_weather else training_rows(table, issue_date, with_weather=False)
    result.n_train[lead] = int(len(train))
    if len(train) < cfg.model.min_train_rows:
        result.notes.append(
            f"lead {lead}: {len(train)} training days, {cfg.model.min_train_rows} are needed"
        )
        return None
    if use_weather:
        for column in WX_FEATURES:
            current[column] = float(live[column])

    model = QuantileForecaster(FEATURES_ALL if use_weather else FEATURES_NO_WEATHER, cfg.model).fit(
        train
    )
    quantiles = model.predict(current).iloc[0]
    p10, p50, p90 = (float(quantiles[name]) for name in model.names)

    offset = calibration_offset(history, lead, issue_date, cfg)
    low, high = widen(np.array([p10]), np.array([p50]), np.array([p90]), offset)

    persistence = float(current["pm_lag1"].iloc[0])
    climatology = float(
        Climatology().fit(train["target_date"], train["y"]).predict(pd.DatetimeIndex([target]))[0]
    )
    cams_raw = float("nan")
    if cams_daily is not None and target in cams_daily.index:
        cams_raw = float(cams_daily.loc[target])
    cams_corrected = cams_raw * cams_ratio if cams_ratio is not None else float("nan")

    inputs = {c: float(current[c].iloc[0]) for c in model.features_used}
    inputs["n_train"] = float(len(train))
    return {
        "issue_date": issue_date,
        "issued_at": issued_at,
        "city": data.city.id,
        "lead": lead,
        "target_date": target,
        "model": MODEL_NAME,
        "calibrated": offset is not None,
        "weather_used": bool(use_weather),
        "p10_raw": p10,
        "p50": p50,
        "p90_raw": p90,
        "p10": float(low[0]),
        "p90": float(high[0]),
        "band": naqi.band_index(p50),
        "persistence": persistence,
        "climatology": climatology,
        "cams_raw": cams_raw,
        "cams_corrected": cams_corrected,
        "features": features_json(inputs),
    }
