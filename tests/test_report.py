import pandas as pd

from foodprices.report import write_report
from foodprices.track import DriftResult


def scores():
    row = {"mape": 0.22, "median_ape": 0.14, "coverage": 0.57}
    return pd.DataFrame({"same_price": row, "lgbm": row | {"mape": 0.23}}).T


def report(method="same_price", **change):
    live = {"method": method, "reason": "Nothing beat it.", "rise_on": False}
    odd = pd.DataFrame(
        [["Kano, Dawanau", "Yams", "kg", "2026-11", 100.0, 350.0]],
        columns=["market", "product", "unit", "month", "previous", "value"],
    )
    given = {
        "month": "2026-11",
        "champion": {h: live for h in (1, 3, 6)},
        "scores": {h: scores() for h in (1, 3, 6)},
        "track": pd.DataFrame(),
        "drift": DriftResult(0.1, False),
        "silent_markets": ["Biu"],
        "odd_prices": odd,
    }
    return write_report(**given | change)


def test_report_says_when_the_simple_guess_won():
    assert "The simple guess stays live" in report()
    assert "The simple guess stays live" not in report("lgbm")


def test_report_lists_silent_markets_and_odd_prices():
    text = report()
    assert "Biu" in text and "Yams" in text and "350" in text


def test_report_warns_when_ranges_do_not_hold():
    assert "57%" in report() and "too narrow" in report()


def test_report_says_when_prices_have_moved():
    assert "unusual" in report(drift=DriftResult(0.6, True))


def test_report_marks_live_forecasts():
    track = pd.DataFrame(
        {
            "horizon": [1, 1],
            "error": [0.1, 0.2],
            "same_price_error": [0.2, 0.2],
            "inside_range": [True, False],
        }
    )
    text = report(track=track)
    assert "15.0%" in text and "20.0%" in text and "50%" in text


def test_report_says_when_price_moves_cannot_be_measured():
    text = report(drift=DriftResult(float("nan"), False))
    assert "nan" not in text and "look normal" not in text and "Too few prices" in text
