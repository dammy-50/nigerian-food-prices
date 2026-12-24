import numpy as np
import pandas as pd
import pytest
from conftest import prices

from foodprices import rise
from foodprices.prepare import features, monthly_table
from foodprices.rise import rise_backtest, rise_passes, rose, usual_chance


def test_exactly_20_percent_is_not_a_sharp_rise():
    target = np.log(np.array([120, 120.1, 90]) / 100)
    assert rose(target).tolist() == [False, True, False]


def test_usual_chance_uses_only_known_months():
    # Flat for a year, then up by half every month. At month 12 nothing had risen yet.
    table = monthly_table(prices([100.0] * 12 + [100 * 1.5**i for i in range(1, 13)]))
    f = features(table, 1)
    f = f[f["target"].notna()]
    train, test = f[f["month"] < table.columns[11]], f[f["month"] == table.columns[12]]
    assert usual_chance(train, test["product"]).tolist() == [0.0]


def test_usual_chance_is_the_foods_own_past():
    train = pd.DataFrame({"product": ["A"] * 4 + ["B"] * 2, "target": [0.5, 0, 0, 0, 0.5, 0.5]})
    out = usual_chance(train, pd.Series(["B", "A", "New"]))
    assert out.tolist() == pytest.approx([1, 0.25, 0.5])


def test_rise_backtest_gives_chances(sample, small_models):
    bt = rise_backtest(monthly_table(sample), 3)
    assert bt["chance"].between(0, 1).all() and bt["usual_chance"].between(0, 1).all()
    assert (bt["block"] >= 0).all()


def make(model_good_in):
    rows = []
    for b in range(4):
        good = b in model_good_in
        rows += [(b, 0.9 if good else 0.4, 0.5, True), (b, 0.1 if good else 0.6, 0.5, False)]
    return pd.DataFrame(rows, columns=["block", "chance", "usual_chance", "rose"])


def test_rise_passes_needs_three_blocks():
    assert rise_passes(make({0, 1, 2}))
    assert not rise_passes(make({0, 1}))


def test_rise_must_be_at_least_3_percent_better():
    bt = make({0, 1, 2, 3})
    bt["chance"] = np.where(bt["rose"], 0.505, 0.495)  # better, but only by 2%
    assert not rise_passes(bt)


def test_the_model_never_learns_from_the_months_it_is_tested_on(sample, monkeypatch):
    h, calls = 3, []

    def spy(train, age, now):
        calls.append(1)
        assert (train["month"] + h).max() <= now["month"].min()
        return np.zeros(len(now))

    monkeypatch.setattr(rise, "rise_chance", spy)
    rise_backtest(monthly_table(sample), h)
    assert len(calls) == 8
