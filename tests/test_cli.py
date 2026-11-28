import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from airwatch import cli
from airwatch.cli import EXIT_MORE_TO_DOWNLOAD, build_parser, main
from airwatch.reports import save_status
from airwatch.store import Store
from airwatch.timeutil import now_ist

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def project(tmp_path):
    shutil.copy(ROOT / "config.yaml", tmp_path / "config.yaml")
    return tmp_path


def test_every_command_is_known_to_the_parser_and_has_a_handler():
    parser = build_parser()
    commands = next(a for a in parser._actions if a.dest == "command").choices
    assert set(commands) == set(cli.COMMANDS)
    assert parser.parse_args(["daily", "--force", "--no-llm"]).force
    assert parser.parse_args(["ingest", "--city", "delhi", "--max-requests", "5"]).max_requests == 5


def test_a_missing_configuration_is_reported_not_raised(tmp_path):
    assert main(["--root", str(tmp_path), "status"]) == 2


def test_the_health_report_decides_the_exit_code_of_check_status(project):
    assert main(["--root", str(project), "check-status"]) == 1  # no report yet
    save_status(Store(project), {"overall": "ok", "issue_date": "2026-03-10", "checks": []})
    assert main(["--root", str(project), "check-status"]) == 0
    save_status(
        Store(project),
        {
            "overall": "fail",
            "issue_date": "2026-03-10",
            "checks": [{"scope": "delhi", "name": "download", "level": "fail", "message": "x"}],
        },
    )
    assert main(["--root", str(project), "check-status"]) == 1


def test_status_on_an_empty_project_writes_a_report_that_says_what_is_missing(project):
    assert main(["--root", str(project), "status"]) == 0
    report = json.loads((project / "reports" / "status.json").read_text(encoding="utf-8"))
    assert report["overall"] == "fail"
    assert {c["name"] for c in report["checks"] if c["level"] == "fail"} >= {"data_freshness"}


def test_daily_refuses_to_run_before_the_issue_hour(project, monkeypatch):
    monkeypatch.setattr(cli, "now_ist", lambda: pd.Timestamp("2026-03-10 03:00"))
    assert main(["--root", str(project), "daily"]) == 2
    assert main(["--root", str(project), "forecast"]) == 2


def test_ingest_tells_the_workflow_whether_there_is_more_to_download(project, monkeypatch):
    monkeypatch.setattr(cli, "make_openaq", lambda cfg, **kw: None)
    monkeypatch.setattr(cli, "make_meteo", lambda cfg, **kw: None)

    def outcome(**changes):
        def fake_download(cfg, store, openaq, meteo, now, runs, errors, *, only_cities=None):
            for run in runs.values():
                for name, value in changes.items():
                    setattr(run, name, value)
            if "errors" in changes:
                errors.append("boom")

        monkeypatch.setattr(cli, "download", fake_download)
        return main(["--root", str(project), "ingest"])

    assert outcome() == 0
    assert outcome(stopped_early=True) == EXIT_MORE_TO_DOWNLOAD
    # the weather archive timing out half-way is unfinished work too, not a failure
    assert outcome(weather_error="open-meteo: read timed out") == EXIT_MORE_TO_DOWNLOAD
    assert outcome(ingest_error="refused") == 1
    assert outcome(stopped_early=True, errors=True) == 1  # a failure outranks "more to do"
    assert now_ist().tzinfo is None  # the helpers hand out plain IST wall-clock times


def test_ingest_can_be_given_a_time_allowance_that_both_providers_share(project, monkeypatch):
    seen = {}

    def recorder(name):
        def make(cfg, **kwargs):
            seen[name] = kwargs

        return make

    monkeypatch.setattr(cli, "make_openaq", recorder("openaq"))
    monkeypatch.setattr(cli, "make_meteo", recorder("meteo"))
    monkeypatch.setattr(cli, "download", lambda *args, **kwargs: None)

    assert main(["--root", str(project), "ingest"]) == 0
    assert seen["openaq"]["budget"] is None and seen["meteo"]["budget"] is None

    assert main(["--root", str(project), "ingest", "--max-minutes", "90"]) == 0
    budget = seen["openaq"]["budget"]
    assert budget is seen["meteo"]["budget"] and budget.seconds == 5400
