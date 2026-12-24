import numpy as np
import pandas as pd
import pytest
from conftest import prices

from foodprices import evaluate
from foodprices.evaluate import backtest, score
from foodprices.prepare import features, monthly_table


@pytest.fixture
def table(sample):
    return monthly_table(sample)


def test_training_rows_were_known_when_forecast_was_made(table, monkeypatch):
    h, months, real, seen = 3, features(table, 3)["month"], evaluate.fit_all, []

    def spy(methods, X, y, age):
        seen.append(months.loc[X.index].max())
        assert not np.isnan(y).any()
        return real(("same_price",), X, y, age)

    monkeypatch.setattr(evaluate, "fit_all", spy)
    backtest(table, h, methods=("same_price",))
    # The calendar, not the data: FEWS NET has no prices for February and March 2025.
    first_made = [t - h for t in table.columns[-36:][::3]]
    assert len(seen) == len(first_made) == 12
    assert all(s + h <= made for s, made in zip(seen, first_made, strict=True))


@pytest.mark.parametrize("h", [1, 3, 6])
def test_every_horizon_has_four_blocks(table, h):
    bt = backtest(table, h, methods=("same_price",))
    scored = bt[bt["block"] >= 0]
    assert sorted(scored["block"].unique()) == [0, 1, 2, 3]
    assert scored["target_month"].min() == table.columns[-24]
    assert scored["target_month"].max() == table.columns[-1]
    assert (bt["made"] + h == bt["target_month"]).all()


def test_same_price_forecast_is_the_price_when_it_was_made(table):
    bt = backtest(table, 1, methods=("same_price",))
    np.testing.assert_allclose(bt["predicted"], bt["price_now"])


def test_mape_on_known_numbers_and_warm_up_is_not_scored():
    bt = pd.DataFrame(
        {"method": "m", "predicted": [110.0, 80.0, 900.0], "actual": 100.0, "block": [0, 1, -1]}
    )
    s = score(bt).loc["m"]
    assert s["mape"] == pytest.approx(0.15) and s["median_ape"] == pytest.approx(0.15)
    assert s["block_0"] == pytest.approx(0.10) and s["block_1"] == pytest.approx(0.20)


def test_foods_with_too_few_prices_are_not_tested(sample):
    new = prices([100.0] * 20, start="2025-04", product="New food")
    bt = backtest(monthly_table(pd.concat([sample, new])), 1, methods=("same_price",))
    assert len(bt) and "New food" not in set(bt["product"])
