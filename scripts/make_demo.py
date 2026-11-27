"""Build the dashboard from a made-up city, to look at the layout without any real data.

    python scripts/make_demo.py [--days 6] [--out scratch/site_demo]

It plays the pipeline over a few mornings of the synthetic world used by the tests (fake data
providers, no network), then writes the page with a "Demo data" banner. Nothing it makes is a
measurement or a real forecast, and the output folder is never committed or deployed.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from airwatch.pipeline import run_daily  # noqa: E402
from airwatch.site import build_site  # noqa: E402
from airwatch.store import Store  # noqa: E402
from tests.pipeline_world import CFG, DAY, DAY1, advance, clients, make_worlds  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, default=6, help="mornings to play (default 6)")
    parser.add_argument("--out", default=str(ROOT / "scratch" / "site_demo"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    out = Path(args.out)
    project = out.parent / "demo_project"
    shutil.rmtree(project, ignore_errors=True)
    store = Store(project)
    openaq, meteo = clients(make_worlds(), DAY1)
    now = DAY1
    for step in range(args.days):
        now = DAY1 + step * DAY
        advance(openaq, meteo, now)
        result = run_daily(CFG, store, openaq, meteo, None, now)
        status = result.status["overall"]
        print(f"{now:%Y-%m-%d}: {result.forecasts_added} forecasts, status {status}")
    page = build_site(CFG, store, now, out=out, demo=True)
    print(f"demo page: {page}")


if __name__ == "__main__":
    main()
