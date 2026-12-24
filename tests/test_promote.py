import json

import pandas as pd
import pytest

from foodprices.promote import Decision, decide, read_champion, write_champion


def scores(**methods):
    """scores(lgbm=(0.21, 0.2, 0.2, 0.2, 0.2)): average error, then the four blocks."""
    return pd.DataFrame(methods, index=["mape", *(f"block_{i}" for i in range(4))]).T


def test_3_percent_better_and_3_blocks_wins():
    s = scores(same_price=(0.2230, 0.2, 0.2, 0.2, 0.2), lgbm=(0.2163, 0.1, 0.1, 0.1, 0.3))
    assert decide(s, "same_price").method == "lgbm"


def test_2_percent_better_is_not_enough():
    s = scores(same_price=(0.2230, 0.2, 0.2, 0.2, 0.2), lgbm=(0.2185, 0.1, 0.1, 0.1, 0.1))
    d = decide(s, "same_price")
    assert d.method == "same_price" and "2.0%" in d.reason
    assert "lgbm" not in d.reason and "same_price" not in d.reason  # plain words only


def test_better_on_average_but_only_2_blocks_loses():
    s = scores(same_price=(0.2230, 0.2, 0.2, 0.2, 0.2), lgbm=(0.1500, 0.1, 0.1, 0.3, 0.3))
    d = decide(s, "same_price")
    assert d.method == "same_price" and "2 of 4" in d.reason


def test_live_model_worse_than_same_price_falls_back():
    s = scores(same_price=(0.23, 0.2, 0.2, 0.2, 0.2), lgbm=(0.24, 0.3, 0.3, 0.1, 0.1))
    d = decide(s, "lgbm")
    assert d.method == "same_price" and "worse" in d.reason


def test_live_model_stays_when_nothing_beats_it():
    s = scores(same_price=(0.23, 0.2, 0.2, 0.2, 0.2), lgbm=(0.21, 0.1, 0.1, 0.1, 0.1))
    assert decide(s, "lgbm").method == "lgbm"


def test_when_two_pass_the_lower_error_wins():
    s = scores(
        same_price=(0.30, 0.3, 0.3, 0.3, 0.3),
        lgbm=(0.25, 0.2, 0.2, 0.2, 0.2),
        lgbm_half=(0.24, 0.2, 0.2, 0.2, 0.2),
    )
    assert decide(s, "same_price").method == "lgbm_half"


def test_no_champion_file_starts_with_same_price(tmp_path):
    champion = read_champion(tmp_path / "none.json")
    assert {h: c["method"] for h, c in champion.items()} == dict.fromkeys((1, 3, 6), "same_price")


def test_champion_file_round_trip(tmp_path):
    path = tmp_path / "live" / "champion.json"
    write_champion(path, {h: Decision("lgbm", "why") for h in (1, 3, 6)}, {1: True, 3: False, 6: 0})
    assert read_champion(path)[1] == {"method": "lgbm", "reason": "why", "rise_on": True}
    assert json.loads(path.read_text(encoding="utf-8"))["6"]["rise_on"] is False


def test_unknown_method_in_champion_file_is_refused(tmp_path):
    path = tmp_path / "champion.json"
    path.write_text('{"1": {"method": "magic"}}', encoding="utf-8")
    with pytest.raises(ValueError, match="magic"):
        read_champion(path)


def test_champion_file_is_the_same_on_windows_and_linux(tmp_path):
    path = tmp_path / "champion.json"
    write_champion(path, {1: Decision("lgbm", "why")}, {1: True})
    assert b"\r" not in path.read_bytes()
