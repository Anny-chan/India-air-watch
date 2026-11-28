"""The public dashboard: one self-contained web page plus the open data behind it.

``build_site`` reads what the pipeline wrote (latest forecasts, backtest summary, the ledger and
the health report), puts it in one JSON document, and fills that into the page template in
``airwatch/assets``. The page needs no server and makes no requests to other sites.

Output in ``site/``::

    index.html          the page, with its data inlined
    data.json           the same data, for anyone who wants it
    ledger/*.csv        copies of the ledger files (forecasts, outcomes, advisories)
    .nojekyll           tells GitHub Pages to serve the files as they are
"""

from __future__ import annotations

import json
import os
import re
import shutil
from importlib import resources
from pathlib import Path
from typing import Any

import pandas as pd

from . import ledger, naqi
from .config import Config
from .metrics import jsonable
from .reports import (
    load_backtest_predictions,
    load_backtest_summary,
    load_latest,
    load_status,
    replay_season_note,
    replay_span,
)
from .store import Store, atomic_write_text
from .timeutil import HOUR_FORMAT, as_ns

DEFAULT_REPO = "Anny-chan/India-air-watch"
SERIES_DAYS = 90
LEDGER_FILES = ("forecasts.csv", "outcomes.csv", "advisories.csv")
MARKER = re.compile(r"/\*(STYLE|SCRIPT|DATA)\*/")  # where page.html takes its parts


def repo_url(env: dict[str, str] | None = None) -> str:
    env = os.environ if env is None else env
    return f"https://github.com/{env.get('GITHUB_REPOSITORY') or DEFAULT_REPO}"


def bands() -> list[dict[str, Any]]:
    edges = [0.0, *naqi.BAND_EDGES]
    upper = [*naqi.BAND_EDGES, None]
    return [
        {"name": name, "lo": lo, "hi": hi}
        for name, lo, hi in zip(naqi.BAND_NAMES, edges, upper, strict=True)
    ]


# -- the data document ------------------------------------------------------------------------


def _recent_series(
    cfg: Config,
    backtest: pd.DataFrame | None,
    forecasts: pd.DataFrame,
    outcomes: pd.DataFrame,
    city: str,
    lead: int,
    days: int,
) -> list[list[Any]]:
    """[date, measured, low, median, high, is_live] per target day, newest last.

    The backtest supplies the older days, the ledger the live ones (and the days still ahead,
    which have no measurement yet).
    """
    rows: dict[pd.Timestamp, list[Any]] = {}
    if backtest is not None and len(backtest):
        part = backtest[(backtest["city"].astype(str) == city) & (backtest["lead"] == lead)]
        for _, r in part.iterrows():
            low = r["gbm_cal_low"] if pd.notna(r["gbm_cal_low"]) else r["gbm_p10"]
            high = r["gbm_cal_high"] if pd.notna(r["gbm_cal_high"]) else r["gbm_p90"]
            rows[r["target_date"]] = [r["y"], low, r["gbm_p50"], high, 0]
    measured = outcomes[outcomes["city"].astype(str) == city].set_index("date")["pm25"]
    part = forecasts[(forecasts["city"].astype(str) == city) & (forecasts["lead"] == lead)]
    for _, r in part.iterrows():
        y = measured.get(r["target_date"], float("nan"))
        rows[r["target_date"]] = [y, r["p10"], r["p50"], r["p90"], 1]
    if rows:  # a measured day with no forecast (a gap between replay and live) stays on the line
        for date, value in measured.items():
            if date >= min(rows) and date not in rows:
                rows[date] = [value, float("nan"), float("nan"), float("nan"), 0]
    out: list[list[Any]] = []
    for d in sorted(rows)[-days:]:
        values = [None if pd.isna(v) else round(float(v), 1) for v in rows[d][:4]]
        out.append([d.strftime("%Y-%m-%d"), *values, rows[d][4]])
    return out


def build_data(
    cfg: Config, store: Store, now: pd.Timestamp, *, demo: bool = False
) -> dict[str, Any]:
    """Everything the page shows, as plain JSON-ready data."""
    now = as_ns(pd.Timestamp(now))
    latest = load_latest(store) or {}
    status = load_status(store) or {}
    summary = load_backtest_summary(store) or {}
    backtest = load_backtest_predictions(store)
    span = replay_span(summary)
    forecasts = ledger.load_forecasts(store)
    issued_at = _saved_at(forecasts, latest.get("issue_date"))
    outcomes = ledger.load_outcomes(store)
    scored = ledger.scored(store)
    latest_cities = latest.get("cities", {})
    health = status.get("cities", {})

    cities = []
    for city in cfg.cities:
        today = latest_cities.get(city.id, {})
        cities.append(
            {
                "id": city.id,
                "name": city.name,
                "name_bn": city.local_name("bn"),
                "name_hi": city.local_name("hi"),
                "days": today.get("days", []),
                "advisories": today.get("advisories", {}),
                "notes": today.get("notes", []),
                "health": health.get(city.id, {}),
                "series": {
                    str(lead): _recent_series(
                        cfg, backtest, forecasts, outcomes, city.id, lead, SERIES_DAYS
                    )
                    for lead in cfg.model.leads
                },
            }
        )
    return jsonable(
        {
            "meta": {
                "demo": demo,
                "built_at": now.strftime(HOUR_FORMAT),
                "generated_at": latest.get("generated_at"),
                "issued_at": issued_at,
                "issue_date": latest.get("issue_date"),
                "repo": repo_url(),
                "bands": bands(),
                "leads": list(cfg.model.leads),
                "languages": list(cfg.advisory.languages),
                "alert_thresholds": list(cfg.alerts.thresholds),
                "interval": round(1 - cfg.backtest.interval_alpha, 4),
            },
            "cities": cities,
            "backtest": {
                "generated_at": summary.get("generated_at"),
                "settings": summary.get("settings", {}),
                "cities": summary.get("cities", {}),
                "first_day": span[0] if span else None,
                "last_day": span[1] if span else None,
                "season_note": replay_season_note(*span) if span else None,
            },
            "live": ledger.scorecard(scored, cfg),
            "status": {
                "overall": status.get("overall"),
                "generated_at": status.get("generated_at"),
                "checks": status.get("checks", []),
            },
        }
    )


def _saved_at(forecasts: pd.DataFrame, issue_date: str | None) -> str | None:
    """When the newest forecast of that day was saved, read from the ledger. The report's own
    "generated_at" is the time of the latest run, which can be hours after the forecasts were saved
    (a run that finds them already saved adds nothing)."""
    if not issue_date:
        return None
    rows = forecasts.loc[forecasts["issue_date"] == pd.Timestamp(issue_date), "issued_at"]
    newest = rows.max() if len(rows) else pd.NaT
    return None if pd.isna(newest) else newest.strftime(HOUR_FORMAT)


# -- the page ---------------------------------------------------------------------------------


def _asset(name: str) -> str:
    return (resources.files("airwatch") / "assets" / name).read_text(encoding="utf-8")


def render_html(data: dict[str, Any]) -> str:
    """Fill the page template: styles, script and data are inlined so one file is the site."""
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    # In a <script> element "</script>" or "<!--" inside the text would end or change the element.
    # "<" can only occur inside a JSON string, where \u003c means the same character.
    blob = blob.replace("<", "\\u003c")
    parts = {
        "STYLE": _asset("page.css"),
        "SCRIPT": _asset("page.js"),
        "DATA": blob,
    }
    # One pass, so that text inside the inlined parts is never mistaken for a marker.
    return MARKER.sub(lambda match: parts[match.group(1)], _asset("page.html"))


def build_site(
    cfg: Config,
    store: Store,
    now: pd.Timestamp,
    *,
    out: Path | None = None,
    demo: bool = False,
) -> Path:
    out = Path(out) if out is not None else store.site
    data = build_data(cfg, store, now, demo=demo)
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out / "index.html", render_html(data))
    atomic_write_text(
        out / "data.json", json.dumps(data, ensure_ascii=False, indent=1, sort_keys=False) + "\n"
    )
    atomic_write_text(out / ".nojekyll", "")
    for name in LEDGER_FILES:
        source = store.ledger / name
        if source.exists():
            (out / "ledger").mkdir(exist_ok=True)
            shutil.copyfile(source, out / "ledger" / name)
    return out / "index.html"
