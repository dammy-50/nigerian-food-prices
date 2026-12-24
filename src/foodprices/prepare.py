"""Turn raw prices into one table of months, and into clues for the model."""

import numpy as np
import pandas as pd

from .config import FUELS, LIVESTOCK, SERIES, STATES

MOVES = (1, 2, 3, 6, 12)
CLUES = [
    *(f"move_{k}" for k in MOVES),
    "gap_from_year_average",
    "food_move_1", "food_move_3", "market_move_1", "market_move_3",
    "fuel_move_1", "fuel_move_3",
    "last_year", "target_calendar_month",
    "food_code", "market_code", "price_type_code",
]  # fmt: skip


def monthly_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per price series, one column per month. Missing months stay missing."""
    df = df[df["admin_1"].isin(STATES) & ~df["product"].isin(LIVESTOCK) & (df["value"] > 0)]
    df = df.assign(
        product_source=df["product_source"].fillna("Unknown"),
        month=pd.to_datetime(df["period_date"]).dt.to_period("M"),
    )
    table = df.groupby([*SERIES, "month"])["value"].mean().unstack("month")
    months = pd.period_range(table.columns.min(), table.columns.max(), freq="M", name="month")
    return table.reindex(columns=months)


def food_rows(table: pd.DataFrame) -> pd.DataFrame:
    """Fuel prices are clues, never something to forecast."""
    return table[~table.index.get_level_values("product").isin(FUELS)]


def eligible(table: pd.DataFrame, t: pd.Period) -> pd.Index:
    """Series worth forecasting at month t, judged only on what was known at t."""
    known = food_rows(table).loc[:, table.columns <= t]
    enough = known.iloc[:, -36:].notna().sum(axis=1) >= 30
    recent = known.loc[:, known.columns >= t - 1].notna().any(axis=1)
    return known.index[enough & recent]


def series_name(index: pd.MultiIndex) -> pd.Index:
    return index.map(" | ".join)


def features(table: pd.DataFrame, h: int) -> pd.DataFrame:
    """One row per food series and month: what was known then, and `target`.

    `target` is the log price h months later minus the log price now.
    """
    food = food_rows(table)
    names = food.index.to_frame(index=False)
    log = pd.DataFrame(np.log(food.to_numpy(dtype=float)))
    fuel = table[table.index.get_level_values("product").isin(FUELS)]
    fuel = pd.DataFrame(np.log(fuel.to_numpy(dtype=float)))
    months = table.columns

    def move(k: int) -> pd.DataFrame:
        return log - log.shift(k, axis=1)

    # Compare each fuel series with itself, so one that appears or stops cannot fake a move.
    def fuel_move(k: int) -> np.ndarray:
        average = (fuel - fuel.shift(k, axis=1)).mean().to_numpy(dtype=float)
        return np.tile(average, (len(log), 1))

    def group_move(k: int, by: str) -> pd.DataFrame:
        return move(k).groupby(names[by].to_numpy()).transform("mean")

    def every_month(values) -> np.ndarray:
        return np.tile(np.asarray(values)[:, None], (1, len(months)))

    year_average = log.T.rolling(12, min_periods=6).mean().T
    grids = {
        **{f"move_{k}": move(k) for k in MOVES},
        "gap_from_year_average": log - year_average,
        **{f"food_move_{k}": group_move(k, "product") for k in (1, 3)},
        **{f"market_move_{k}": group_move(k, "market") for k in (1, 3)},
        **{f"fuel_move_{k}": fuel_move(k) for k in (1, 3)},
        # What prices did over these same calendar months a year ago. Already known.
        "last_year": log.shift(12 - h, axis=1) - log.shift(12, axis=1),
        "target_calendar_month": np.tile((months + h).month, (len(log), 1)),
        "food_code": every_month(pd.factorize(names["product"], sort=True)[0]),
        "market_code": every_month(pd.factorize(names["market"], sort=True)[0]),
        "price_type_code": every_month(pd.factorize(names["price_type"], sort=True)[0]),
        "price": food,
        "target": log.shift(-h, axis=1) - log,
    }
    out = pd.DataFrame({k: np.asarray(v).ravel() for k, v in grids.items()})
    out.insert(0, "series", np.repeat(series_name(food.index).to_numpy(), len(months)))
    out.insert(1, "product", np.repeat(names["product"].to_numpy(), len(months)))
    out.insert(2, "month", pd.PeriodIndex(np.tile(months, len(log)), freq="M"))
    return out
