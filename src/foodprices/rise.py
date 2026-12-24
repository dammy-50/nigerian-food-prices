"""The chance of a sharp rise, and whether it is good enough to show."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from .evaluate import block_of, rolling_origin
from .models import SETTINGS, row_weights
from .prepare import CLUES

SHARP = 1.2  # more than 20% above today's price


def rose(target) -> np.ndarray:
    return np.round(np.exp(np.asarray(target, dtype=float)), 9) > SHARP


def usual_chance(train: pd.DataFrame, foods: pd.Series) -> np.ndarray:
    """How often each food rose sharply in the training months."""
    up = pd.Series(rose(train["target"]), index=train.index)
    by_food = up.groupby(train["product"]).mean()
    return foods.map(by_food).fillna(up.mean()).to_numpy(dtype=float)


def rise_chance(train: pd.DataFrame, age_months, now: pd.DataFrame) -> np.ndarray:
    up = rose(train["target"])
    if up.all() or not up.any():  # nothing to learn from
        return np.full(len(now), float(up[0]))
    model = lgb.LGBMClassifier(objective="binary", **SETTINGS)
    model.fit(train[CLUES], up, sample_weight=row_weights(age_months))
    return model.predict_proba(now[CLUES])[:, 1]


def rise_backtest(table: pd.DataFrame, h: int) -> pd.DataFrame:
    parts = [
        pd.DataFrame(
            {
                "series": test["series"],
                "made": test["month"],
                "target_month": test["month"] + h,
                "chance": rise_chance(train, age, test),
                "usual_chance": usual_chance(train, test["product"]),
                "rose": rose(test["target"]),
            }
        )
        for train, age, test in rolling_origin(table, h, warm_up=0)
    ]
    out = pd.concat(parts, ignore_index=True)
    return out.assign(block=block_of(table, out["target_month"]))


def brier(bt: pd.DataFrame, column: str) -> pd.Series:
    """Squared gap between the chance given and what happened. Lower is better."""
    return (bt[column] - bt["rose"].astype(float)) ** 2


def rise_summary(bt: pd.DataFrame) -> dict:
    """The numbers behind the verdict, for the record."""
    return {
        "passes": rise_passes(bt),
        "model_error": round(float(brier(bt, "chance").mean()), 6),
        "usual_error": round(float(brier(bt, "usual_chance").mean()), 6),
    }


def rise_passes(bt: pd.DataFrame) -> bool:
    """At least 3% better than the food's usual chance, and better in 3 of 4 blocks."""
    model, usual = brier(bt, "chance"), brier(bt, "usual_chance")
    wins = (model.groupby(bt["block"]).mean() < usual.groupby(bt["block"]).mean()).sum()
    return bool(model.mean() <= 0.97 * usual.mean() and wins >= 3)
