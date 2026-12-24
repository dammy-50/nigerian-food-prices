"""Test each method on past months, using only what was known at the time."""

import numpy as np
import pandas as pd

from .models import METHODS, fit_all
from .prepare import CLUES, eligible, features, series_name

BLOCK_MONTHS = 6
WARM_UP = 12  # extra months before the scored ones, so the first ranges have errors to use


def months_since(t: pd.Period, months: pd.Series) -> np.ndarray:
    return t.ordinal - pd.PeriodIndex(months).asi8


def rows_to_forecast(table: pd.DataFrame, f: pd.DataFrame, made: pd.Period) -> pd.DataFrame:
    """Rows of `f` for series that were worth forecasting, and had a price, in month `made`."""
    names = series_name(eligible(table, made))
    return f[(f["month"] == made) & f["series"].isin(names) & f["price"].notna()]


def rolling_origin(
    table: pd.DataFrame, h: int, months: int = 24, refit_every: int = 3, warm_up: int = WARM_UP
):
    """Yield (training rows, their age in months, rows to forecast) for each refit.

    Every training row's target month had already happened when the first forecast in its
    group was made.
    """
    f = features(table, h)
    known = f[f["target"].notna()]
    start = len(table.columns) - months - warm_up
    targets = table.columns[max(start, 0) :]
    for i in range(0, len(targets), refit_every):
        made = [t - h for t in targets[i : i + refit_every]]
        train = known[(known["month"] + h) <= made[0]]
        test = pd.concat([rows_to_forecast(table, known, m) for m in made])
        if len(train) and len(test):
            yield train, months_since(made[0], train["month"]), test


def block_of(table: pd.DataFrame, target_month: pd.Series, months: int = 24) -> np.ndarray:
    """0 to 3 for the four six-month blocks that are scored, -1 for the warm-up."""
    first = table.columns[-months].ordinal
    return np.maximum((pd.PeriodIndex(target_month).asi8 - first) // BLOCK_MONTHS, -1)


def backtest(
    table: pd.DataFrame,
    h: int,
    methods=METHODS,
    months: int = 24,
    refit_every: int = 3,
) -> pd.DataFrame:
    """One row per method, series and month. Warm-up rows have block -1."""
    parts = []
    for train, age, test in rolling_origin(table, h, months, refit_every):
        fitted = fit_all(methods, train[CLUES], train["target"].to_numpy(), age)
        for name, model in fitted.items():
            parts.append(
                pd.DataFrame(
                    {
                        "series": test["series"],
                        "product": test["product"],
                        "made": test["month"],
                        "target_month": test["month"] + h,
                        "method": name,
                        "price_now": test["price"],
                        "predicted": test["price"] * np.exp(model.predict(test[CLUES])),
                        "actual": test["price"] * np.exp(test["target"]),
                    }
                )
            )
    out = pd.concat(parts, ignore_index=True)
    out["block"] = block_of(table, out["target_month"], months)
    return out


def score(bt: pd.DataFrame) -> pd.DataFrame:
    """Average error of each method, overall and in each six-month block."""
    bt = bt[bt["block"] >= 0]
    error = (bt["predicted"] / bt["actual"] - 1).abs()
    by_method = error.groupby(bt["method"])
    blocks = error.groupby([bt["method"], bt["block"]]).mean().unstack("block")
    blocks.columns = [f"block_{b}" for b in blocks.columns]
    return pd.concat(
        [by_method.mean().rename("mape"), by_method.median().rename("median_ape"), blocks], axis=1
    )
