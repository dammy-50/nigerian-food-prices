import numpy as np
import pandas as pd
import pytest
from conftest import prices

from foodprices.evaluate import backtest
from foodprices.prepare import monthly_table
from foodprices.promote import read_champion
from foodprices.ranges import add_ranges
from foodprices.track import drift, make_forecasts, mark, save_forecasts

SAME = read_champion("no such file")


@pytest.fixture(scope="module")
def table():
    from conftest import FIXTURE

    return monthly_table(pd.read_csv(FIXTURE))


@pytest.fixture(scope="module")
def backtests(table, small_models):
    return {h: backtest(table, h, methods=("same_price", "lgbm")) for h in (1, 3, 6)}


def test_forecasts_have_ranges_and_say_how_often_they_held(table, backtests):
    f = make_forecasts(table, SAME, backtests)
    assert set(f["horizon"]) == {1, 3, 6} and set(f["method"]) == {"same_price"}
    assert (f["low"] < f["high"]).all() and f["rise_chance"].isna().all()
    np.testing.assert_allclose(f["predicted"], f["price_now"], atol=0.01)
    held = add_ranges(backtests[1]).query("method == 'same_price'")
    expected = held["actual"].between(held["low"], held["high"]).mean()
    assert f.loc[f["horizon"] == 1, "range_held"].iloc[0] == pytest.approx(expected, abs=0.005)


def test_live_model_and_rise_chance_are_used_when_switched_on(table, backtests):
    on = {h: {"method": "lgbm", "reason": "", "rise_on": True} for h in (1, 3, 6)}
    f = make_forecasts(table, on, backtests)
    assert (f["predicted"] != f["price_now"]).mean() > 0.9
    assert f["rise_chance"].between(0, 1).all()


def test_silent_market_uses_last_price_and_says_which_month(table, backtests):
    late = table.copy()
    kano = late.index.get_level_values("admin_1") == "Kano"
    late.iloc[kano, -1] = np.nan
    f = make_forecasts(late, SAME, backtests).query("horizon == 1").set_index("admin_1")
    last = table.columns[-1]
    assert set(f.loc["Kano", "made_from_month"]) == {str(last - 1)}
    assert set(f.loc["Kano", "target_month"]) == {str(last)}
    assert set(f.loc["Oyo", "made_from_month"]) == {str(last)}
    assert f["price_now"].notna().all()


def test_second_run_in_a_month_does_not_overwrite(table, backtests, tmp_path):
    f = make_forecasts(table, SAME, backtests)
    path = save_forecasts(f, tmp_path, table.columns[-1])
    before = path.read_bytes()
    assert save_forecasts(f.assign(predicted=1.0), tmp_path, table.columns[-1]) == path
    assert path.name == f"{table.columns[-1]}.csv" and path.read_bytes() == before


def saved(tmp_path, **change):
    table = monthly_table(prices([100, 100, 110, 150]))
    row = dict(zip(table.index.names, table.index[0], strict=True))
    row |= {"made_from_month": "2020-02", "horizon": 1, "target_month": "2020-03"}
    row |= {"price_now": 100.0, "predicted": 121.0, "low": 105.0, "high": 130.0}
    row |= {"range_held": 0.8, "rise_chance": None, "method": "lgbm"}
    pd.DataFrame([row | change]).to_csv(tmp_path / "2020-02.csv", index=False)
    return table


def test_mark_scores_same_price_alongside(tmp_path):
    m = mark(tmp_path, saved(tmp_path)).iloc[0]
    assert m["actual"] == 110
    assert m["error"] == pytest.approx(0.1) and m["same_price_error"] == pytest.approx(1 / 11)
    assert m["inside_range"]


def test_mark_skips_months_that_have_not_happened(tmp_path):
    assert mark(tmp_path, saved(tmp_path, target_month="2020-05")).empty


def test_mark_with_nothing_saved_is_empty(tmp_path):
    assert mark(tmp_path / "none", monthly_table(prices([1, 2]))).empty


def test_drift_flags_a_doubling_and_not_a_quiet_period():
    rng = np.random.default_rng(0)
    steps = rng.normal(0, 0.05, (60, 40))
    index = pd.MultiIndex.from_tuples(
        [("Kano", "M", f"Food {i}", "Retail", "kg", "Local") for i in range(60)],
        names=["admin_1", "market", "product", "price_type", "unit", "product_source"],
    )
    months = pd.period_range("2020-01", periods=40, freq="M", name="month")
    quiet = pd.DataFrame(100 * np.exp(steps.cumsum(axis=1)), index, months)
    loud = quiet.copy()
    loud.iloc[:, -1] *= 2
    assert not drift(quiet).moved
    assert drift(loud).moved and drift(loud).score > drift(quiet).score
