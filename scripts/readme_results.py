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

ROOT = Path(__file__).resolve().parent.parent
START, END = "<!-- results:start -->", "<!-- results:end -->"
LEAD_NAMES = {0: "today", 1: "tomorrow", 2: "the day after"}


def _percent(value: float | None, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:+.0f}%" if signed else f"{value * 100:.0f}%"


def _number(value: float | None, digits: int = 1, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def _rows(summary: dict[str, Any], names: dict[str, str]):
    """(city name, lead, metrics) for every city and lead that has a backtest."""
    for city_id, leads in summary["cities"].items():
        for lead, metrics in sorted(leads.items(), key=lambda item: int(item[0])):
            if metrics.get("n"):
                yield names.get(city_id, city_id.title()), int(lead), metrics


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(" --- " for _ in header) + "|"]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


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
        "**How big is the typical miss, and is it better than yesterday's value?**",
        "",
        *_table(
            [
                "City",
                "Forecast for",
                "Days tested",
                "Model",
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
