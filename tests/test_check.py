from datetime import date

import pandas as pd
from conftest import prices

from foodprices.check import check

TODAY = date(2020, 6, 10)  # prices([..5 values..]) ends on 2020-05-31


def test_good_data_passes():
    result = check(prices([100] * 5), TODAY)
    assert result.ok and result.errors == [] and result.newest == date(2020, 5, 31)


def test_missing_column_is_an_error():
    assert "unit" in check(prices([100] * 5).drop(columns="unit"), TODAY).errors[0]


def test_blank_unit_is_an_error():
    df = prices([100] * 5)
    df.loc[2, "unit"] = None
    assert not check(df, TODAY).ok


def test_zero_or_negative_price_is_an_error():
    assert not check(prices([100, 0, 100, 100, 100]), TODAY).ok
    assert not check(prices([100, -5, 100, 100, 100]), TODAY).ok


def test_price_that_is_not_a_number_is_an_error():
    df = prices([100] * 5).astype({"value": object})
    df.loc[1, "value"] = "N/A?"
    assert not check(df, TODAY).ok


def test_future_date_is_an_error():
    assert not check(prices([100] * 5), date(2020, 5, 30)).ok


def test_unreadable_date_is_an_error():
    df = prices([100] * 5)
    df.loc[1, "period_date"] = "soon"
    assert not check(df, TODAY).ok


def test_silent_market_is_listed_and_the_run_continues():
    df = pd.concat([prices([100] * 5), prices([100] * 3, market="Quiet", admin_1="Yobe")])
    result = check(df, TODAY)
    assert result.ok and result.silent_markets == ["Quiet"]


def test_market_missing_only_the_latest_month_is_not_silent():
    df = pd.concat([prices([100] * 5), prices([100] * 4, market="Late", admin_1="Yobe")])
    assert check(df, TODAY).silent_markets == []


def test_no_recent_prices_anywhere_is_an_error():
    assert check(prices([100] * 5), date(2020, 8, 14)).ok  # 75 days old
    assert not check(prices([100] * 5), date(2020, 8, 15)).ok  # 76 days old


def test_no_rows_is_an_error():
    assert not check(prices([]), TODAY).ok


def test_big_jump_is_listed_not_removed():
    df = prices([100, 350, 340, 100, 100])
    before = df.copy()
    result = check(df, TODAY)
    assert result.ok
    assert result.odd_prices["value"].tolist() == [350, 100]
    pd.testing.assert_frame_equal(df, before)


def test_a_hole_in_the_middle_is_an_error():
    df = prices([100] * 24)
    result = check(df.drop(index=range(10, 14)), date(2021, 12, 31))
    assert "2020-11" in result.errors[0] and "2021-02" in result.errors[0]


def test_a_month_with_far_fewer_prices_than_usual_is_an_error():
    foods = [prices([100] * 24, product=f"Food {i}") for i in range(10)]
    df = pd.concat(foods, ignore_index=True)
    thin = (df["period_date"] == "2021-06-30") & (df["product"] != "Food 0")
    result = check(df[~thin], date(2021, 12, 31))
    assert "2021-06" in result.errors[0]


def test_the_newest_month_may_be_thin_because_markets_report_late():
    foods = [prices([100] * (24 if i == 0 else 23), product=f"Food {i}") for i in range(10)]
    assert check(pd.concat(foods), date(2021, 12, 31)).ok


def test_months_fews_net_never_had_are_not_errors():
    df = prices([100] * 24, start="2024-01")
    gone = df["period_date"].str[:7].isin(["2025-02", "2025-03"])
    assert check(df[~gone], date(2025, 12, 31)).ok
