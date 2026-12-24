import numpy as np
import pandas as pd
import pytest

from foodprices.ranges import add_ranges, coverage


def made_up(n_months=50, per_month=100, h=1, foods=1, seed=0):
    rng = np.random.default_rng(seed)
    n = n_months * per_month
    made = pd.period_range("2020-01", periods=n_months, freq="M").repeat(per_month)
    return pd.DataFrame(
        {
            "method": "m",
            "product": np.arange(n) % foods,
            "made": made,
            "target_month": made + h,
            "predicted": 100.0,
            "actual": 100 * np.exp(rng.normal(0, 0.2, n)),
            "block": np.where(np.arange(n) < 10 * per_month, -1, 0),
        }
    )


def test_ranges_cover_about_80_percent():
    out = add_ranges(made_up())
    assert 0.77 < coverage(out) < 0.83
    assert (out["low"] < out["predicted"]).all() and (out["high"] > out["predicted"]).all()


def test_warm_up_months_are_dropped():
    assert (add_ranges(made_up())["block"] >= 0).all()


def test_ranges_ignore_errors_not_yet_known():
    bt = made_up(h=3)
    t = bt["made"].unique()[30]
    changed = bt.copy()
    changed.loc[changed["target_month"] > t, "actual"] *= 5
    a, b = (add_ranges(x) for x in (bt, changed))
    now = a["made"] == t
    assert now.any()
    pd.testing.assert_frame_equal(a.loc[now, ["low", "high"]], b.loc[now, ["low", "high"]])


def test_a_jumpy_food_gets_a_wider_range():
    bt = made_up(foods=2)
    calm = bt["product"] == 0
    bt.loc[calm, "actual"] = 100 + (bt.loc[calm, "actual"] - 100) / 10
    out = add_ranges(bt)
    width = (out["high"] - out["low"]).groupby(out["product"]).mean()
    assert width[1] > 5 * width[0]


def test_a_food_with_few_errors_borrows_from_all_foods():
    bt = made_up(per_month=100, foods=100)  # one error per food per month: under 40 at first
    first = add_ranges(bt).query("made == made.min()")
    assert first["high"].nunique() == 1


def test_coverage_counts_prices_inside():
    bt = pd.DataFrame({"actual": [1, 5, 9], "low": 2, "high": 9})
    assert coverage(bt) == pytest.approx(2 / 3)
