import json
from datetime import date

import pandas as pd
import pytest
from conftest import KANO
from fastapi.testclient import TestClient

from foodprices.api import create_app

ASK = {"market": "Kano, Dawanau", "product": "Millet (Pearl)", "price_type": "Wholesale"}


def row(**change):
    names = ["admin_1", "market", "product", "price_type", "unit", "product_source"]
    base = dict(zip(names, KANO, strict=True)) | {
        "made_from_month": "2026-11", "horizon": 3, "target_month": "2027-02",
        "price_now": 100.0, "predicted": 100.0, "low": 80.0, "high": 130.0,
        "range_held": 0.77, "rise_chance": None, "method": "same_price",
    }  # fmt: skip
    return base | change


@pytest.fixture
def ask(tmp_path):
    def build(rows=None, today=date(2026, 12, 24), rise_on=False, track=None):
        folder = tmp_path / "forecasts"
        folder.mkdir(exist_ok=True)
        pd.DataFrame([row(price_now=1.0)]).to_csv(folder / "2026-10.csv", index=False)
        pd.DataFrame(rows or [row()]).to_csv(folder / "2026-11.csv", index=False)
        live = {"method": "same_price", "reason": "", "rise_on": rise_on}
        text = json.dumps({h: live for h in ("1", "3", "6")})
        (tmp_path / "champion.json").write_text(text, encoding="utf-8")
        if track is not None:
            track.to_csv(tmp_path / "track_record.csv", index=False)
        client = TestClient(create_app(tmp_path, today=lambda: today))
        return lambda path="/forecast", **q: client.get(path, params=q)

    return build


def test_forecast_returns_price_range_and_method(ask):
    body = ask()(**ASK, months=3).json()
    f = body["forecasts"][0]
    assert (f["price_now"], f["predicted"], f["low"], f["high"]) == (100, 100, 80, 130)
    assert f["method"] == "same_price" and f["range_held"] == 0.77
    assert f["made_from_month"] == "2026-11" and f["target_month"] == "2027-02"
    assert f["unit"] == "100_kg" and "FEWS NET" in body["source"]


def test_names_can_be_typed_in_any_case(ask):
    reply = ask()(market=" kano, dawanau ", product="MILLET (pearl)", price_type="wholesale",
                  months=3)  # fmt: skip
    assert reply.status_code == 200


@pytest.mark.parametrize("name", ["market", "product", "price_type"])
def test_unknown_name_returns_404_with_valid_choices(ask, name):
    reply = ask()(**ASK | {name: "Nowhere"}, months=3)
    assert reply.status_code == 404
    assert reply.json()["detail"]["choices"] == [ASK[name]]


@pytest.mark.parametrize("months", ["2", "0", "soon", None])
def test_months_must_be_1_3_or_6(ask, months):
    assert ask()(**ASK, months=months).status_code == 422


def test_horizon_with_no_forecast_is_404(ask):
    assert ask()(**ASK, months=6).status_code == 404


def test_old_data_carries_a_warning(ask):
    # Prices run to 30 November 2026.
    assert ask(today=date(2027, 2, 13))(**ASK, months=3).json()["warning"] is None  # 75 days
    assert "old" in ask(today=date(2027, 2, 14))(**ASK, months=3).json()["warning"]  # 76 days


def test_rise_chance_is_hidden_when_it_failed_its_test(ask):
    rows = [row(rise_chance=0.4)]
    assert ask(rows, rise_on=False)(**ASK, months=3).json()["forecasts"][0]["rise_chance"] is None
    assert ask(rows, rise_on=True)(**ASK, months=3).json()["forecasts"][0]["rise_chance"] == 0.4


def test_two_units_returns_both_forecasts(ask):
    body = ask([row(), row(unit="kg", price_now=1.2)])(**ASK, months=3).json()
    assert {f["unit"] for f in body["forecasts"]} == {"100_kg", "kg"}


def test_health_and_markets(ask):
    get = ask()
    assert get("/health").json() == {
        "status": "ok", "prices_up_to": "2026-11", "days_old": 24, "stale": False
    }  # fmt: skip
    kano = get("/markets").json()["markets"][0]
    assert kano["state"] == "Kano" and kano["foods"] == ["Millet (Pearl)"]


def test_track_record_before_and_after_marking(ask):
    assert ask()("/track-record").json()["results"] == []
    track = pd.DataFrame(
        {
            "horizon": [1, 1],
            "error": [0.1, 0.3],
            "same_price_error": [0.2, 0.2],
            "inside_range": [True, False],
        }
    )
    assert ask(track=track)("/track-record").json()["results"] == [
        {"months": 1, "forecasts": 2, "error": 0.2, "same_price_error": 0.2, "in_range": 0.5}
    ]


def test_no_saved_forecasts_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="no saved forecasts"):
        create_app(tmp_path)
