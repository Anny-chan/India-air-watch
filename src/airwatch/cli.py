"""The command line: ``python -m airwatch <command>``.

Commands, in the order a day uses them: ``discover``, ``ingest``, ``backtest``, ``forecast``,
``status``, ``site``; ``daily`` runs the whole sequence. ``probe`` is a one-off check of the real
services and ``check-status`` turns the health report into an exit code for the workflow.

Exit codes: 0 all went well, 1 something failed, 2 the command could not start (a configuration
problem, or ``daily`` before the hour at which forecasts are issued), 10 (``ingest`` only) the
request budget ran out before everything was downloaded: run it again to continue.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .clients import make_llm, make_meteo, make_openaq
from .config import ConfigError, load_config
from .dataset import load_city
from .http import TimeBudget
from .ingest import refresh_stations
from .monitor import CityRun, run_checks
from .pipeline import (
    TooEarly,
    build_latest,
    download,
    issue_forecasts,
    publish_advisories,
    record_outcomes,
    run_backtests,
    run_daily,
)
from .reports import load_status, save_latest, save_status
from .store import Store
from .timeutil import now_ist

log = logging.getLogger("airwatch")

EXIT_MORE_TO_DOWNLOAD = 10


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="airwatch", description="India Air Watch: PM2.5 forecasts scored in public."
    )
    parser.add_argument("--root", default=".", help="project folder (default: the current one)")
    parser.add_argument("--config", default=None, help="configuration file (default: config.yaml)")
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug messages")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    daily = commands.add_parser("daily", help="the whole morning run")
    daily.add_argument("--force", action="store_true", help="run even before issue_after_hour")
    daily.add_argument(
        "--force-backtest", action="store_true", help="re-run the weekly backtest now"
    )
    daily.add_argument("--no-llm", action="store_true", help="write advisories from templates only")

    commands.add_parser("discover", help="list the PM2.5 stations around each city")

    ingest = commands.add_parser("ingest", help="download readings, weather and CAMS values")
    ingest.add_argument("--city", action="append", help="only this city (repeatable)")
    ingest.add_argument("--max-requests", type=int, help="stop after this many OpenAQ requests")
    ingest.add_argument(
        "--max-minutes",
        type=float,
        help="stop asking the data providers after this many minutes; what was saved is kept "
        "and the next run continues",
    )

    commands.add_parser("backtest", help="replay the past and save the results")

    forecast = commands.add_parser("forecast", help="issue today's forecasts and advisories")
    forecast.add_argument("--force", action="store_true", help="run even before issue_after_hour")
    forecast.add_argument("--no-llm", action="store_true", help="templates only")

    commands.add_parser("status", help="check the health of the data and write reports/status.json")
    commands.add_parser("check-status", help="exit with an error if reports/status.json says fail")
    commands.add_parser("site", help="build the dashboard into site/")

    probe = commands.add_parser("probe", help="call every real endpoint once and save the answers")
    probe.add_argument("--city", default=None, help="city id (default: the first configured)")
    probe.add_argument("--out", default="probe_out", help="folder for the saved answers")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    try:
        cfg = load_config(args.config or Path(args.root) / "config.yaml")
        store = Store(args.root)
        return COMMANDS[args.command](args, cfg, store)
    except ConfigError as error:
        log.error("configuration problem: %s", error)
        return 2
    except TooEarly as error:
        log.error("%s", error)
        return 2


# -- the commands -----------------------------------------------------------------------------


def _print_status(status: dict) -> None:
    print(f"overall: {status['overall']}  (issue date {status['issue_date']})")
    for check in status["checks"]:
        if check["level"] != "ok":
            print(f"  [{check['level']}] {check['scope']}/{check['name']}: {check['message']}")


def cmd_daily(args, cfg, store) -> int:
    llm = None if args.no_llm else make_llm()
    result = run_daily(
        cfg,
        store,
        make_openaq(cfg),
        make_meteo(cfg),
        llm,
        now_ist(),
        force=args.force,
        force_backtest=args.force_backtest,
    )
    print(
        f"forecasts added: {result.forecasts_added}, outcomes added: {result.outcomes_added}, "
        f"backtest run: {result.backtest_ran}"
    )
    for error in result.errors:
        print(f"error: {error}")
    _print_status(result.status)
    return 1 if result.status["overall"] == "fail" else 0


def cmd_discover(args, cfg, store) -> int:
    stations = refresh_stations(cfg, make_openaq(cfg), store, now_ist(), force=True)
    summary = stations.groupby("city")["sensor_id"].count()
    for city in cfg.cities:
        print(f"{city.name}: {int(summary.get(city.id, 0))} PM2.5 sensors")
    return 0


def cmd_ingest(args, cfg, store) -> int:
    now = now_ist()
    runs = {c.id: CityRun(c.id) for c in cfg.cities}
    errors: list[str] = []
    only = set(args.city) if args.city else None
    # one allowance for both providers: the run stops asking when it is used up
    budget = TimeBudget(args.max_minutes * 60) if args.max_minutes else None
    download(
        cfg,
        store,
        make_openaq(cfg, max_requests=args.max_requests, budget=budget),
        make_meteo(cfg, budget=budget),
        now,
        runs,
        errors,
        only_cities=only,
    )
    for run in runs.values():
        if only and run.city not in only:
            continue
        print(
            f"{run.city}: {run.rows_downloaded} readings from {run.sensors_requested} sensors"
            + (" (stopped early, run again to continue)" if run.stopped_early else "")
            + (f"; {run.failed_sensors} sensors failed" if run.failed_sensors else "")
            + (f"; ERROR {run.ingest_error}" if run.ingest_error else "")
            + (f"; weather: {run.weather_error}" if run.weather_error else "")
        )
    for error in errors:
        print(f"error: {error}")
    if errors or any(r.ingest_error for r in runs.values()):
        return 1
    # Unfinished work (the request budget ran out, or the weather archive timed out half-way) is
    # not a failure: what was saved is kept and the next run carries on.
    unfinished = any(r.stopped_early or r.weather_error for r in runs.values())
    return EXIT_MORE_TO_DOWNLOAD if unfinished else 0


def cmd_backtest(args, cfg, store) -> int:
    datas = {c.id: load_city(cfg, store, c) for c in cfg.cities}
    ran = run_backtests(cfg, store, datas, now_ist())
    print("backtest saved to reports/backtest/" if ran else "not enough history for a backtest yet")
    return 0


def cmd_forecast(args, cfg, store) -> int:
    now = now_ist()
    if now.hour < cfg.model.issue_after_hour and not args.force:
        raise TooEarly(f"it is {now:%H:%M} IST; use --force to issue forecasts now")
    datas = {c.id: load_city(cfg, store, c) for c in cfg.cities}
    runs = {c.id: CityRun(c.id) for c in cfg.cities}
    record_outcomes(cfg, store, datas, now)
    added = issue_forecasts(cfg, store, make_meteo(cfg), datas, runs, now)
    publish_advisories(cfg, store, None if args.no_llm else make_llm(), now)
    save_latest(store, build_latest(cfg, store, now, runs))
    status = run_checks(cfg, store, now, datas, runs)
    save_status(store, status)
    print(f"forecasts added: {added}")
    _print_status(status)
    return 1 if status["overall"] == "fail" else 0


def cmd_status(args, cfg, store) -> int:
    datas = {c.id: load_city(cfg, store, c) for c in cfg.cities}
    status = run_checks(cfg, store, now_ist(), datas)
    save_status(store, status)
    _print_status(status)
    return 0


def cmd_check_status(args, cfg, store) -> int:
    status = load_status(store)
    if status is None:
        print("no reports/status.json yet")
        return 1
    _print_status(status)
    return 1 if status["overall"] == "fail" else 0


def cmd_site(args, cfg, store) -> int:
    from .site import build_site

    path = build_site(cfg, store, now_ist())
    print(f"dashboard written to {path}")
    return 0


def cmd_probe(args, cfg, store) -> int:
    from .probe import run_probe

    city = args.city or cfg.cities[0].id
    report = run_probe(cfg, city, Path(args.out), now_ist())
    for name, step in report["steps"].items():
        print(f"{'ok  ' if step['ok'] else 'FAIL'} {name}")
    return 0 if report["all_ok"] else 1


COMMANDS = {
    "daily": cmd_daily,
    "discover": cmd_discover,
    "ingest": cmd_ingest,
    "backtest": cmd_backtest,
    "forecast": cmd_forecast,
    "status": cmd_status,
    "check-status": cmd_check_status,
    "site": cmd_site,
    "probe": cmd_probe,
}
