"""Price ranges built from the mistakes each method really made in the past."""

import numpy as np
import pandas as pd

ENOUGH = 40  # past errors a food needs before it gets a range of its own


def error_band(past: pd.DataFrame, foods: pd.Series, level: float = 0.8) -> pd.DataFrame:
    """Multipliers (low, high) for each entry of `foods`, from past forecasts of one method."""
    tail = (1 - level) / 2
    errors = np.log(past["actual"] / past["predicted"])
    everyone = errors.quantile([tail, 1 - tail]).to_numpy()
    band = {}
    for food, own in errors.groupby(past["product"]):
        if len(own) >= ENOUGH:
            band[food] = own.quantile([tail, 1 - tail]).to_numpy()
    values = np.array([band.get(food, everyone) for food in foods]).reshape(-1, 2)
    return pd.DataFrame(np.exp(values), index=foods.index, columns=["low", "high"])


def add_ranges(bt: pd.DataFrame, level: float = 0.8) -> pd.DataFrame:
    """Add `low` and `high`, using only errors already known when each forecast was made.

    Warm-up rows teach the first ranges and are then dropped.
    """
    parts = []
    for _, one in bt.groupby("method"):
        for made, now in one[one["block"] >= 0].groupby("made"):
            past = one[one["target_month"] <= made]
            band = error_band(past, now["product"], level)
            parts.append(
                now.assign(low=now["predicted"] * band["low"], high=now["predicted"] * band["high"])
            )
    return pd.concat(parts).sort_index()


def coverage(bt: pd.DataFrame) -> float:
    """Share of real prices that landed inside their range."""
    return float(bt["actual"].between(bt["low"], bt["high"]).mean())
