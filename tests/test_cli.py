import json
import shutil
from datetime import date

import pandas as pd
import pytest
from conftest import FIXTURE, prices

from foodprices import cli
from foodprices.prepare import monthly_table
from foodprices.promote import Decision, read_champion, write_champion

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
        cli.main(["check", "2026-11"], today=TODAY)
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
    for step in (["check", "2026-11"], ["prepare"], ["mark"]):
        cli.main(step, today=TODAY)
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


def test_check_measures_age_from_the_month_asked_for_not_from_today(project):
    cli.main(["check", "2026-11"], today=date(2028, 1, 1))
    assert (project / "data/check.json").exists()
    with pytest.raises(SystemExit):
        cli.main(["check", "2027-04"], today=date(2028, 1, 1))


def ready_to_promote(project, lgbm):
    """One month of prices, `lgbm` live, and test scores where the simple guess has 0.200."""
    cli.save(monthly_table(prices([100, 100])), cli.MONTHLY, index=True)
    write_champion(
        cli.CHAMPION, dict.fromkeys((1, 3, 6), Decision("lgbm", "old")), {1: 1, 3: 1, 6: 1}
    )
    blocks = {f"block_{i}": 0.2 for i in range(4)}
    methods = {"same_price": {"mape": 0.2} | blocks, "lgbm": {"mape": lgbm} | blocks}
    for h in (1, 3, 6):
        text = json.dumps({"rise": {"passes": False}, "methods": methods})
        cli.write(cli.SCORES.format(h), text)


def test_promote_judges_against_the_saved_champion(project):
    ready_to_promote(project, lgbm=0.198)  # better by 1%: enough to stay, not to win
    cli.main(["promote"], today=TODAY)
    assert read_champion(cli.CHAMPION)[3]["method"] == "lgbm"
    assert not read_champion(cli.CHAMPION)[3]["rise_on"]


def test_nothing_goes_live_or_off_after_the_months_forecasts_are_saved(project):
    ready_to_promote(project, lgbm=0.3)
    cli.write(cli.FORECASTS / "2020-02.csv", "saved")
    before = cli.CHAMPION.read_bytes()
    cli.main(["promote"], today=TODAY)
    assert cli.CHAMPION.read_bytes() == before
