"""scripts/commit_data.sh, the step every workflow uses to save its data, run against a real
(throwaway) git remote: a first run with missing folders, nothing to commit, and a lost race."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "commit_data.sh"

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None or shutil.which("bash") is None, reason="needs git and bash"
)


def git(cwd: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def save(clone: Path, message: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "GITHUB_REF_NAME": "main", "COMMIT_RETRY_SECONDS": "0"}
    return subprocess.run(
        ["bash", str(SCRIPT), message], cwd=clone, env=env, capture_output=True, text=True
    )


@pytest.fixture
def remote_and_clones(tmp_path):
    remote = tmp_path / "remote.git"
    git(tmp_path, "init", "--bare", "-b", "main", str(remote))
    first, second = tmp_path / "first", tmp_path / "second"
    git(tmp_path, "clone", "--quiet", str(remote), str(first))
    (first / "README.md").write_text("project\n")
    git(first, "add", "README.md")
    git(first, "commit", "--quiet", "-m", "start")
    git(first, "push", "--quiet", "origin", "HEAD:main")
    git(tmp_path, "clone", "--quiet", str(remote), str(second))
    return remote, first, second


def test_a_first_run_with_only_some_folders_is_saved(remote_and_clones):
    remote, first, _ = remote_and_clones
    (first / "data").mkdir()
    (first / "data" / "hours.csv").write_text("hour,value\n")
    (first / "site").mkdir()
    (first / "site" / "index.html").write_text("<html>")  # built output is never saved
    result = save(first, "Download history")
    assert result.returncode == 0, result.stderr
    assert git(remote, "log", "-1", "--format=%s", "main") == "Download history"
    assert git(remote, "ls-tree", "-r", "--name-only", "main").splitlines() == [
        "README.md",
        "data/hours.csv",
    ]


def test_nothing_new_is_not_an_error_and_makes_no_commit(remote_and_clones):
    remote, first, _ = remote_and_clones
    before = git(remote, "rev-parse", "main")
    result = save(first, "Daily run")
    assert result.returncode == 0 and "Nothing new" in result.stdout
    assert git(remote, "rev-parse", "main") == before


def test_a_lost_race_is_retried_after_updating_the_branch(remote_and_clones):
    remote, first, second = remote_and_clones
    (second / "ledger").mkdir()
    (second / "ledger" / "forecasts.csv").write_text("issue_date\n")
    assert save(second, "Daily run").returncode == 0  # gets there first
    (first / "data").mkdir()
    (first / "data" / "hours.csv").write_text("hour,value\n")
    result = save(first, "Download history")  # its push is rejected, then rebased and accepted
    assert result.returncode == 0, result.stderr
    assert "rejected" in result.stdout
    assert git(remote, "log", "--format=%s", "main").splitlines() == [
        "Download history",
        "Daily run",
        "start",
    ]
    assert "ledger/forecasts.csv" in git(remote, "ls-tree", "-r", "--name-only", "main")
