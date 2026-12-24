from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from foodprices.config import COLUMNS

FIXTURE = Path(__file__).parent / "fixtures" / "fews_sample.csv"
KANO = ("Kano", "Kano, Dawanau", "Millet (Pearl)", "Wholesale", "100_kg", "Local")


@pytest.fixture
def sample():
    return pd.read_csv(FIXTURE)


def prices(values, start="2020-01", series=KANO, **change):
    """One made-up series. prices([100, 110], product="Yams") changes one part of its name."""
    names = ["admin_1", "market", "product", "price_type", "unit", "product_source"]
    parts = {**dict(zip(names, series, strict=True)), **change}
    months = pd.period_range(start, periods=len(values), freq="M")
    df = pd.DataFrame({**parts, "period_date": months.end_time.strftime("%Y-%m-%d")})
    df["value"] = np.asarray(values, dtype=float)
    return df[COLUMNS]


@pytest.fixture(scope="module")
def small_models():
    """Fewer trees, for tests that check the wiring and not the forecasts."""
    from foodprices.models import SETTINGS

    before = SETTINGS["n_estimators"]
    SETTINGS["n_estimators"] = 20
    yield
    SETTINGS["n_estimators"] = before
