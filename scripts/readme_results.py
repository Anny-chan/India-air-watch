"""Put the backtest numbers into the README's Results section.

    python scripts/readme_results.py           # rewrite the section from the backtest report
    python scripts/readme_results.py --check   # exit 1 if README.md does not match the report

Every number is copied from the report the pipeline wrote (``reports/backtest/summary.json``);
none is typed by hand. The section sits between two marker comments in README.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
START, END = "<!-- results:start -->", "<!-- results:end -->"
LEAD_NAMES = {0: "today", 1: "tomorrow", 2: "the day after"}


def _percent(value: float | None, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    shown = round(value * 100) + 0  # "+ 0" turns a rounded -0 into 0
    return f"{shown:+d}%" if signed and shown else f"{shown:d}%"


def _number(value: float | None, digits: int = 1, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    shown = round(value, digits) + 0.0
    return f"{shown:+.{digits}f}" if signed and shown else f"{shown:.{digits}f}"


def _rows(summary: dict[str, Any], names: dict[str, str]):
    """(city name, lead, metrics) for every city and lead that has a backtest, cities in the
    order of the configuration file."""
    order = {city_id: place for place, city_id in enumerate(names)}
    for city_id, leads in sorted(
        summary["cities"].items(), key=lambda item: order.get(item[0], len(order))
    ):
        for lead, metrics in sorted(leads.items(), key=lambda item: int(item[0])):
            if metrics.get("n"):
                yield names.get(city_id, city_id.title()), int(lead), metrics


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(" --- " for _ in header) + "|"]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def _months(first: str, last: str) -> list[int]:
    """The calendar months (1-12) that the days first..last touch."""
    days = pd.date_range(first, last, freq="D")
    return sorted({int(day.month) for day in days})


def _season_sentence(first: str, last: str) -> str:
    covered = _months(first, last)
    names = {12: "December", 1: "January"}
    missing = [names[m] for m in (12, 1) if m not in covered]
    span = f"{pd.Timestamp(first):%B} to {pd.Timestamp(last):%B}"
    if not missing:
        return (
            f"The replay runs from {span} and includes December and January, when PM2.5 in "
            "north India is usually highest."
        )
    return (
        f"The replay runs from {span}. It has no days in {' or '.join(missing)}, when PM2.5 in "
        "north India is usually highest, so these numbers say little about the winter smog."
    )


def _reading(found: list[tuple[str, int, dict[str, Any]]]) -> list[str]:
    """Sentences computed from the numbers themselves, so they cannot disagree with the tables."""
    total = len(found)
    better = sum(m["models"]["gbm"]["mae"] < m["models"]["persistence"]["mae"] for _, _, m in found)
    sure = sum(m["skill_vs_persistence"]["gbm"]["ci_low"] > 0 for _, _, m in found)
    linear = sum(m["models"]["ridge"]["mae"] < m["models"]["gbm"]["mae"] for _, _, m in found)
    held = [m["interval"]["coverage_calibrated"] for _, _, m in found]
    helped = sum(m["weather_gain"]["mae_reduction"] > 0 for _, _, m in found)
    sure_weather = sum(m["weather_gain"]["ci_low"] > 0 for _, _, m in found)
    first = min(m["first_target"] for _, _, m in found)
    last = max(m["last_target"] for _, _, m in found)
    return [
        f"- The boosted model's typical miss was smaller than yesterday's value repeated in "
        f"{better} of {total} city and forecast-day combinations; its 95% interval was entirely "
        f"above zero in {sure} of them.",
        f"- The linear model's typical miss was smaller than the boosted model's in {linear} of "
        f"{total}.",
        f"- The 80% ranges held on {_percent(min(held))} to {_percent(max(held))} of the days "
        "(the aim is 80%).",
        f"- The weather forecast lowered the typical miss in {helped} of {total}, with a 95% "
        f"interval entirely above zero in {sure_weather}.",
        f"- {_season_sentence(first, last)}",
    ]


def render(summary: dict[str, Any], names: dict[str, str]) -> str:
    """The markdown that goes between the markers."""
    found = list(_rows(summary, names))
    if not found:
        return "The backtest has not produced numbers yet."
    settings = summary.get("settings", {})
    first = min(m["first_target"] for _, _, m in found)
    last = max(m["last_target"] for _, _, m in found)
    unit = "typical miss = mean absolute error in µg/m³ (smaller is better)"

    accuracy, ranges, weather = [], [], []
    for city, lead, m in found:
        label = [city, LEAD_NAMES.get(lead, f"{lead} days ahead")]
        models = m["models"]
        skill = m["skill_vs_persistence"]["gbm"]
        accuracy.append(
            [*label, str(m["n"])]
            + [_number(models[k]["mae"]) for k in ("gbm", "persistence", "climatology", "ridge")]
            + [
                f"{_percent(skill['value'], True)} ({_percent(skill['ci_low'], True)} "
                f"to {_percent(skill['ci_high'], True)})"
            ]
        )
        interval, bands = m["interval"], m["bands"]
        ranges.append(
            [
                *label,
                _percent(interval["coverage_calibrated"]),
                _number(interval["width_calibrated"]),
                _percent(bands["gbm"]["exact"]),
                _percent(bands["persistence"]["exact"]),
                _percent(bands["gbm"]["within_one"]),
            ]
        )
        gain = m["weather_gain"]
        weather.append(
            [
                *label,
                _number(models["gbm_noweather"]["mae"]),
                _number(models["gbm"]["mae"]),
                f"{_number(gain['mae_reduction'], 1, True)} ({_number(gain['ci_low'], 1, True)} "
                f"to {_number(gain['ci_high'], 1, True)})",
            ]
        )

    lines = [
        f"Replay of the past, {first} to {last}. The model is retrained every "
        f"{settings.get('refit_every_days', '?')} days on days that had finished, and the first "
        f"{settings.get('min_train_days', '?')} days of data are used for training only. "
        f"{unit[0].upper() + unit[1:]}.",
        "",
        *_reading(found),
        "",
        "**How big is the typical miss, and is it better than yesterday's value?**",
        "",
        *_table(
            [
                "City",
                "Forecast for",
                "Days tested",
                "Boosted model",
                "Yesterday repeated",
                "Usual for the season",
                "Linear model",
                "Better than yesterday (95% interval)",
            ],  # fmt: skip
            accuracy,
        ),
        "",
        "**Do the 80% ranges hold, and is the air-quality band right?**",
        "",
        *_table(
            [
                "City",
                "Forecast for",
                "80% range held",
                "Average width (µg/m³)",
                "Band right (model)",
                "Band right (yesterday repeated)",
                "Band right or one off (model)",
            ],  # fmt: skip
            ranges,
        ),
        "",
        "**Does the weather forecast help?** (typical miss without it, with it, and the "
        "difference with a 95% interval; a positive difference means it helped)",
        "",
        *_table(["City", "Forecast for", "Without weather", "With weather", "Difference"], weather),
        "",
        f"Copied from `reports/backtest/summary.json` (written {summary.get('generated_at', '?')} "
        "IST) by `scripts/readme_results.py`. Intervals come from a block bootstrap over runs of "
        "consecutive days.",
    ]
    return "\n".join(lines)


def update(readme: str, block: str) -> str:
    """Replace what lies between the markers; fail loudly if the markers are not there."""
    if (
        readme.count(START) != 1
        or readme.count(END) != 1
        or readme.index(START) > readme.index(END)
    ):
        raise ValueError(f"README.md must contain {START} and {END} exactly once, in that order")
    head, rest = readme.split(START)
    _, tail = rest.split(END)
    return f"{head}{START}\n{block}\n{END}{tail}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument(
        "--check", action="store_true", help="only report whether README.md is current"
    )
    args = parser.parse_args(argv)
    root = Path(args.root)

    summary_path = root / "reports" / "backtest" / "summary.json"
    if not summary_path.exists():
        print(f"{summary_path} does not exist: run the backtest first", file=sys.stderr)
        return 2
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    sys.path.insert(0, str(root / "src"))
    from airwatch.config import load_config

    names = {c.id: c.name for c in load_config(root / "config.yaml").cities}
    readme_path = root / "README.md"
    current = readme_path.read_text(encoding="utf-8")
    new = update(current, render(summary, names))
    if args.check:
        print("README.md is up to date" if new == current else "README.md is out of date")
        return 0 if new == current else 1
    readme_path.write_text(new, encoding="utf-8")
    print(f"README.md results section written from {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
