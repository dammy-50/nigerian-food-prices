"""The three ways to make a forecast. The list is fixed, so none can win by many tries."""

from collections.abc import Iterable
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np

# How much of the model's predicted move each method uses.
SHARE = {"same_price": 0.0, "lgbm": 1.0, "lgbm_half": 0.5}
METHODS = tuple(SHARE)

SETTINGS = {
    "n_estimators": 300,
    "learning_rate": 0.03,
    "num_leaves": 15,
    "min_child_samples": 60,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.7,
    "reg_lambda": 5,
    "random_state": 0,
    "deterministic": True,
    "force_row_wise": True,
    "n_jobs": 2,
    "verbose": -1,
}
HALF_LIFE_MONTHS = 48  # a row this old counts half as much as a new one


def row_weights(age_months) -> np.ndarray:
    return 0.5 ** (np.asarray(age_months) / HALF_LIFE_MONTHS)


@dataclass(frozen=True)
class Fitted:
    share: float
    model: lgb.LGBMRegressor | None = None

    def predict(self, X) -> np.ndarray:
        """The expected log move in price."""
        if self.model is None:
            return np.zeros(len(X))
        return self.share * self.model.predict(X)


def fit_all(methods: Iterable[str], X, y, age_months) -> dict[str, Fitted]:
    """Fit several methods. They share one model, so it is trained only once."""
    if unknown := set(methods) - set(METHODS):
        raise ValueError(f"unknown method: {', '.join(sorted(unknown))}")
    model = None
    if any(SHARE[m] for m in methods):
        model = lgb.LGBMRegressor(objective="l1", **SETTINGS)
        model.fit(X, y, sample_weight=row_weights(age_months))
    return {m: Fitted(SHARE[m], model if SHARE[m] else None) for m in methods}


def fit(method: str, X, y, age_months) -> Fitted:
    return fit_all([method], X, y, age_months)[method]
