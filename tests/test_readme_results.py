import importlib.util
import json
import shutil
from pathlib import Path

import pytest

from airwatch import metrics as m
from tests.test_metrics import predictions

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "readme_results.py"
ROOT = SCRIPT.parent.parent
spec = importlib.util.spec_from_file_location("readme_results", SCRIPT)
readme_results = importlib.util.module_from_spec(spec)
spec.loader.exec_module(readme_results)

README = f"""# Title

## Results

{readme_results.START}
placeholder
{readme_results.END}

## After
text
"""


def summary():
    """A backtest summary built by the real evaluation code, so its shape is the real one."""
    metrics = {
        city: {
            str(lead): m.jsonable(
                m.evaluate_predictions(
                    predictions(seed=seed + lead),
                    thresholds=(60.0, 90.0),
                    alpha=0.2,
                    block=7,
                    samples=100,
                )
            )
            for lead in (0, 1)
        }
        for seed, city in enumerate(("kolkata", "delhi"))
    }
    return {
        "generated_at": "2026-11-28 14:00",
        "settings": {"min_train_days": 365, "refit_every_days": 30},
        "cities": metrics,
    }


def test_the_tables_are_filled_from_the_report_and_nothing_else():
    data = summary()
    block = readme_results.render(data, {"kolkata": "Kolkata", "delhi": "Delhi"})
    kolkata = data["cities"]["kolkata"]["0"]

    assert "Kolkata | today | 120 |" in block and "Delhi | tomorrow |" in block
    assert f"{kolkata['models']['gbm']['mae']:.1f}" in block
    assert f"{kolkata['models']['persistence']['mae']:.1f}" in block
    skill = kolkata["skill_vs_persistence"]["gbm"]
    assert f"{skill['value'] * 100:+.0f}% ({skill['ci_low'] * 100:+.0f}% to" in block
    assert f"{kolkata['interval']['coverage_calibrated'] * 100:.0f}%" in block
    assert "2025-01-01 to 2025-04-30" in block  # the first and last day tested, from the report
    assert "every 30 days" in block and "first 365 days" in block
    assert "2026-11-28 14:00" in block and "scripts/readme_results.py" in block


def test_the_sentences_under_the_heading_are_counted_from_the_numbers(tmp_path):
    data = summary()
    block = readme_results.render(data, {"kolkata": "Kolkata", "delhi": "Delhi"})
    found = [m for leads in data["cities"].values() for m in leads.values()]

    better = sum(m["models"]["gbm"]["mae"] < m["models"]["persistence"]["mae"] for m in found)
    sure = sum(m["skill_vs_persistence"]["gbm"]["ci_low"] > 0 for m in found)
    linear = sum(m["models"]["ridge"]["mae"] < m["models"]["gbm"]["mae"] for m in found)
    helped = sum(m["weather_gain"]["mae_reduction"] > 0 for m in found)
    held = [m["interval"]["coverage_calibrated"] for m in found]

    total = len(found)
    assert f"repeated in {better} of {total} city" in block
    assert f"entirely above zero in {sure} of them" in block
    assert f"smaller than the boosted model's in {linear} of {total}" in block
    assert f"lowered the typical miss in {helped} of {total}" in block
    low, high = round(min(held) * 100), round(max(held) * 100)
    assert f"held on {low}% to {high}% of the days" in block


def test_the_season_sentence_says_which_winter_months_the_replay_lacks():
    said = readme_results._season_sentence
    assert "February to November" in said("2026-02-21", "2026-11-27")
    assert "no days in December or January" in said("2026-02-21", "2026-11-27")
    assert "no days in December" in said("2025-01-01", "2025-04-30")
    assert "no days in January" in said("2025-11-01", "2025-12-31")
    assert "includes December and January" in said("2025-11-01", "2026-03-31")


def test_cities_come_in_the_order_of_the_configuration_and_zero_has_no_sign():
    block = readme_results.render(summary(), {"delhi": "Delhi", "kolkata": "Kolkata"})
    assert block.index("| Delhi | today |") < block.index("| Kolkata | today |")
    assert readme_results._percent(-0.004, signed=True) == "0%"
    assert readme_results._percent(0.126, signed=True) == "+13%"
    assert readme_results._percent(-0.126, signed=True) == "-13%"
    assert readme_results._number(-0.04, 1, signed=True) == "0.0"
    assert readme_results._number(2.26, 1, signed=True) == "+2.3"


def test_a_report_without_numbers_says_so_instead_of_inventing_any():
    empty = {"generated_at": "x", "settings": {}, "cities": {"kolkata": {"0": {"n": 0}}}}
    assert readme_results.render(empty, {}) == "The backtest has not produced numbers yet."


def test_only_the_text_between_the_markers_changes_and_a_second_run_changes_nothing():
    block = readme_results.render(summary(), {})
    once = readme_results.update(README, block)
    assert once.startswith("# Title\n\n## Results\n") and once.endswith("## After\ntext\n")
    assert "placeholder" not in once and block in once
    assert readme_results.update(once, block) == once


@pytest.mark.parametrize(
    "broken",
    [
        "no markers at all",
        f"{readme_results.START} only a start",
        f"{readme_results.END} before {readme_results.START}",
        f"{readme_results.START}{readme_results.END}{readme_results.START}{readme_results.END}",
    ],
)
def test_missing_or_misplaced_markers_are_an_error(broken):
    with pytest.raises(ValueError, match="exactly once"):
        readme_results.update(broken, "x")


def test_the_command_writes_and_checks_the_readme(tmp_path, capsys):
    (tmp_path / "reports" / "backtest").mkdir(parents=True)
    (tmp_path / "reports" / "backtest" / "summary.json").write_text(json.dumps(summary()))
    (tmp_path / "README.md").write_text(README)
    shutil.copy(ROOT / "config.yaml", tmp_path / "config.yaml")

    assert readme_results.main(["--root", str(tmp_path), "--check"]) == 1  # not written yet
    assert readme_results.main(["--root", str(tmp_path)]) == 0
    assert "Kolkata | today |" in (tmp_path / "README.md").read_text()
    assert readme_results.main(["--root", str(tmp_path), "--check"]) == 0
    assert "up to date" in capsys.readouterr().out


def test_without_a_report_the_command_explains_what_to_run_first(tmp_path, capsys):
    (tmp_path / "README.md").write_text(README)
    assert readme_results.main(["--root", str(tmp_path)]) == 2
    assert "run the backtest first" in capsys.readouterr().err
