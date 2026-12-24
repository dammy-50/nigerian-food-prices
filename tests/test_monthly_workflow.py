from pathlib import Path

import pytest
import yaml

FOLDER = Path(__file__).parents[1] / ".github" / "workflows"


@pytest.fixture(scope="module")
def monthly():
    return yaml.safe_load((FOLDER / "monthly.yml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def commands(monthly):
    steps = [s for job in monthly["jobs"].values() for s in job["steps"]]
    return "\n".join(s.get("run", "") for s in steps)


def test_runs_on_day_10_and_by_hand(monthly):
    on = monthly[True]  # YAML reads the key `on` as true
    assert on["schedule"][0]["cron"].split()[2:] == ["10", "*", "*"]
    assert "workflow_dispatch" in on


def test_has_only_the_access_it_needs(monthly):
    assert monthly["permissions"] == {
        "contents": "write", "pull-requests": "write", "issues": "write"
    }  # fmt: skip


def test_never_pushes_to_main(commands):
    pushes = [line for line in commands.splitlines() if "git push" in line]
    assert pushes and all('"$BRANCH"' in line and "main" not in line for line in pushes)
    assert "gh pr merge" not in commands


def test_old_forecasts_are_marked_before_models_are_compared(commands):
    assert commands.index("dvc repro mark") < commands.index("dvc repro\n")


def test_a_failure_opens_an_issue(monthly):
    steps = [s for job in monthly["jobs"].values() for s in job["steps"]]
    issue = [s for s in steps if "gh issue create" in s.get("run", "")]
    assert len(issue) == 1 and issue[0]["if"] == "failure()"


def test_the_tests_run_before_new_prices_are_fetched(commands):
    # GitHub does not start CI for a pull request that a workflow opened.
    assert commands.index("pytest") < commands.index("new-month")


def test_running_a_failed_job_again_uses_a_new_branch(commands):
    assert "github.run_attempt" in commands
