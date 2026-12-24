import numpy as np
import pandas as pd
import pytest
from conftest import prices

from foodprices.prepare import CLUES, eligible, features, monthly_table


def test_two_units_stay_two_series():
    table = monthly_table(pd.concat([prices([100, 100]), prices([1, 1], unit="kg")]))
    assert table.shape == (2, 2)
    assert sorted(table.iloc[:, 0]) == [1, 100]


def test_missing_months_stay_missing():
    table = monthly_table(prices([100, 100, 100, 100]).drop(index=2))
    assert table.shape[1] == 4 and np.isnan(table.iloc[0, 2])


def test_blank_source_is_kept():
    df = prices([100, 100])
    df["product_source"] = None
    assert len(monthly_table(df)) == 1


def test_eligible_needs_30_of_36_months_and_a_recent_price():
    ok, gappy, quiet = [100.0] * 36, [np.nan] * 7 + [100.0] * 29, [100.0] * 34 + [np.nan] * 2
    df = pd.concat(
        [prices(ok), prices(gappy, product="Yams"), prices(quiet, product="Bread")]
    ).dropna()
    table = monthly_table(df)
    assert eligible(table, table.columns[-1]).get_level_values("product").tolist() == [
        "Millet (Pearl)"
    ]


def test_eligible_ignores_later_months(sample):
    table = monthly_table(sample)
    t = table.columns[60]
    hidden = table.copy()
    hidden.loc[:, hidden.columns > t] = np.nan
    assert len(eligible(table, t)) > 0
    assert eligible(table, t).equals(eligible(hidden, t))


def test_fuels_and_livestock_are_not_forecast(sample):
    goats = prices([100] * 107, start="2018-01", product="Goats (Male)")
    table = monthly_table(pd.concat([sample, goats]))
    foods = set(eligible(table, table.columns[-1]).get_level_values("product"))
    assert foods and not foods & {"Gasoline", "Diesel", "Goats (Male)"}
    assert not set(features(table, 1)["product"]) & {"Gasoline", "Diesel", "Goats (Male)"}


@pytest.mark.parametrize("h", [1, 3, 6])
def test_features_never_see_the_future(sample, h):
    table = monthly_table(sample)
    t = table.columns[60]
    changed = table.copy()
    changed.loc[:, changed.columns > t] *= np.linspace(3, 10, (table.columns > t).sum())
    a, b = features(table, h), features(changed, h)
    a, b = (x.loc[x["month"] <= t, ["series", "month", *CLUES]] for x in (a, b))
    assert len(a) > 100
    pd.testing.assert_frame_equal(a, b)


def test_clues_and_target_on_known_numbers():
    f = features(monthly_table(prices([100.0 * 1.1**i for i in range(24)])), 3)
    row = f.iloc[15]
    assert row["move_1"] == pytest.approx(np.log(1.1))
    assert row["move_12"] == pytest.approx(12 * np.log(1.1))
    assert row["last_year"] == pytest.approx(3 * np.log(1.1))
    assert row["target"] == pytest.approx(3 * np.log(1.1))
    assert row["target_calendar_month"] == 7  # row 15 is April 2021, plus 3 months
    assert f["target"].tail(3).isna().all()


def test_local_and_imported_food_stay_two_series():
    table = monthly_table(
        pd.concat([prices([100, 100]), prices([200, 200], product_source="Import")])
    )
    assert sorted(table.iloc[:, 0]) == [100, 200]


def test_food_and_market_moves_are_averages():
    up, flat = [100.0 * 1.1**i for i in range(24)], [100.0] * 24
    same_market = pd.concat([prices(up), prices(flat, product="Yams")])
    same_food = pd.concat([prices(up), prices(flat, market="Biu", admin_1="Borno")])
    for df, clue in ((same_market, "market_move_1"), (same_food, "food_move_1")):
        f = features(monthly_table(df), 1)
        assert f[clue].dropna().unique() == pytest.approx(np.log(1.1) / 2)
