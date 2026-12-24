"""Answer questions about the saved forecasts. It only reads files, so it needs no model."""

import json
import os
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from .config import STALE_DAYS

SOURCE = "Prices: FEWS NET (Famine Early Warning Systems Network), https://fews.net"
SHOWN = [
    "admin_1", "market", "product", "price_type", "unit", "product_source",
    "made_from_month", "target_month", "price_now", "predicted", "low", "high",
    "range_held", "rise_chance", "method",
]  # fmt: skip


def create_app(live_dir: Path | str, today: Callable[[], date] = date.today) -> FastAPI:
    live_dir = Path(live_dir)
    files = sorted((live_dir / "forecasts").glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no saved forecasts in {live_dir / 'forecasts'}")
    month = pd.Period(files[-1].stem, "M")
    forecasts = pd.read_csv(files[-1])
    champion = json.loads((live_dir / "champion.json").read_text(encoding="utf-8"))
    track_file = live_dir / "track_record.csv"
    track = pd.read_csv(track_file) if track_file.exists() else pd.DataFrame()

    app = FastAPI(
        title="Nigerian food price forecasts",
        description=(
            "Forecasts for nine markets in seven states. `low` and `high` aim to hold the real "
            "price 80% of the time. `range_held` is how often they really did in tests. This is "
            f"a demonstration, not advice. {SOURCE}"
        ),
    )

    def days_old() -> int:
        return (today() - month.end_time.date()).days

    def pick(rows: pd.DataFrame, column: str, asked: str) -> pd.DataFrame:
        found = rows[rows[column].str.casefold() == asked.strip().casefold()]
        if found.empty:
            choices = sorted(rows[column].unique())
            name = column.replace("_", " ")
            raise HTTPException(404, {"error": f"unknown {name}: {asked}", "choices": choices})
        return found

    @app.get("/health")
    def health() -> dict:
        age = days_old()
        return {
            "status": "ok",
            "prices_up_to": str(month),
            "days_old": age,
            "stale": age > STALE_DAYS,
        }

    @app.get("/markets")
    def markets() -> dict:
        return {
            "markets": [
                {
                    "state": state,
                    "market": market,
                    "foods": sorted(rows["product"].unique()),
                    "price_types": sorted(rows["price_type"].unique()),
                }
                for (state, market), rows in forecasts.groupby(["admin_1", "market"])
            ]
        }

    @app.get("/forecast")
    def forecast(
        market: str,
        product: str,
        price_type: str,
        months: Annotated[Literal["1", "3", "6"], Query(description="Months ahead")],
    ) -> dict:
        rows = pick(forecasts, "market", market)
        rows = pick(rows, "product", product)
        rows = pick(rows, "price_type", price_type)
        rows = rows[rows["horizon"] == int(months)][SHOWN].astype(object)
        if rows.empty:
            why = "the newest price for this food came in late"
            raise HTTPException(404, {"error": f"no {months}-month forecast: {why}"})
        if not champion[months]["rise_on"]:
            rows["rise_chance"] = None
        age = days_old()
        return {
            "months_ahead": int(months),
            "currency": "NGN",
            "forecasts": rows.where(rows.notna(), None).to_dict("records"),
            "warning": f"The newest prices are {age} days old." if age > STALE_DAYS else None,
            "source": SOURCE,
        }

    @app.get("/track-record")
    def track_record() -> dict:
        results = [
            {
                "months": int(h),
                "forecasts": len(t),
                "error": round(float(t["error"].mean()), 4),
                "same_price_error": round(float(t["same_price_error"].mean()), 4),
                "in_range": round(float(t["inside_range"].mean()), 4),
            }
            for h, t in (track.groupby("horizon") if len(track) else ())
        ]
        note = "Only forecasts saved before the real price was known are counted."
        return {"note": note, "results": results}

    return app


def from_environment() -> FastAPI:
    """Used by the container: uvicorn --factory foodprices.api:from_environment"""
    return create_app(os.environ.get("LIVE_DIR", "live"))
