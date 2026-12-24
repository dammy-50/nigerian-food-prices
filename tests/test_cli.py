import json
import shutil
from datetime import date

import pandas as pd
import pytest
from conftest import FIXTURE

from foodprices import cli

TODAY = date(2026, 12, 24)


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data/raw").mkdir(parents=True)
    shutil.copy(FIXTURE, tmp_path / "data/raw/prices.csv")
    return tmp_path


def test_check_command_stops_the_pipeline_on_bad_data(project, capsys):
    raw = project / "data/raw/prices.csv"
    pd.read_csv(raw).assign(value=-1).to_csv(raw, index=False)
    with pytest.raises(SystemExit) as stop:
        cli.main(["check"], today=TODAY)
    assert stop.value.code == 1
    assert "negative" in capsys.readouterr().err
    assert not (project / "data/check.json").exists()


def test_fetch_never_asks_for_an_unfinished_month(project, monkeypatch):
    asked = []

    def fake(start, end):
        asked.append((start, end))
        return pd.read_csv(FIXTURE)

    monkeypatch.setattr(cli, "fetch_prices", fake)
    cli.main(["fetch", "2026-11"], today=TODAY)
    assert asked == [(date(2008, 1, 1), date(2026, 11, 30))]
    with pytest.raises(SystemExit):
        cli.main(["fetch", "2026-12"], today=TODAY)


def test_new_month_points_at_the_last_finished_month(project):
    cli.main(["new-month"], today=date(2027, 1, 10))
    assert (project / "params.yaml").read_text().strip() == 'through: "2026-12"'


def test_whole_pipeline_runs_on_the_sample(project, small_models):
    for step in ("check", "prepare", "mark"):
        cli.main([step], today=TODAY)
    for h in ("1", "3", "6"):
        cli.main(["evaluate", h], today=TODAY)
    for step in ("promote", "forecast", "report"):
        cli.main([step], today=TODAY)

    champion = json.loads((project / "live/champion.json").read_text())
    assert set(champion) == {"1", "3", "6"}
    rise = json.loads((project / "reports/scores_h3.json").read_text())["rise"]
    assert rise["passes"] == champion["3"]["rise_on"]
    assert 0 <= rise["model_error"] <= 1 and 0 <= rise["usual_error"] <= 1
    forecasts = pd.read_csv(project / "live/forecasts/2026-11.csv")
    assert set(forecasts["horizon"]) == {1, 3, 6} and forecasts["predicted"].gt(0).all()
    assert "2026-11" in (project / "reports/latest.txt").read_text(encoding="utf-8")

    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{(project / 'mlflow.db').as_posix()}")
    runs = mlflow.search_runs(experiment_names=["food-prices"])
    assert len(runs) == 9 and runs["metrics.mape"].notna().all()
    assert runs["tags.data_sha256"].str.len().eq(64).all()
