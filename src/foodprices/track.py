"""Save live forecasts before the real prices arrive, then mark them afterwards."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import SERIES
from .evaluate import months_since
from .models import fit
from .prepare import CLUES, eligible, features, food_rows, series_name
from .ranges import add_ranges, coverage, error_band
from .rise import rise_chance

MOVED = 0.25  # the usual rule of thumb for a population stability index


def make_forecasts(
    table: pd.DataFrame, champion: dict[int, dict], backtests: dict[int, pd.DataFrame]
) -> pd.DataFrame:
    """Forecast every current series with the live method for each horizon.

    A series with no price in the latest month is forecast from the month before, and
    `made_from_month` says so. If its target month is already over, it is left out.
    """
    index = eligible(table, table.columns[-1])
    names = index.to_frame(index=False).set_index(series_name(index))
    parts = []
    for h, live in champion.items():
        f = features(table, h)
        train = f[f["target"].notna()]
        age = months_since(table.columns[-1], train["month"])
        now = f[f["series"].isin(names.index) & f["price"].notna()]
        now = now.sort_values("month").groupby("series").tail(1).sort_values("series")
        now = now[now["month"] + h > table.columns[-1]]

        model = fit(live["method"], train[CLUES], train["target"].to_numpy(), age)
        predicted = now["price"] * np.exp(model.predict(now[CLUES]))
        past = backtests[h][backtests[h]["method"] == live["method"]]
        band = error_band(past, now["product"])
        out = names.loc[now["series"]].reset_index(drop=True)
        values = {
            "made_from_month": now["month"].astype(str),
            "horizon": h,
            "target_month": (now["month"] + h).astype(str),
            "price_now": now["price"].round(2),
            "predicted": predicted.round(2),
            "low": (predicted * band["low"]).round(2),
            "high": (predicted * band["high"]).round(2),
            "range_held": round(coverage(add_ranges(past)), 2),
            "rise_chance": rise_chance(train, age, now).round(2) if live["rise_on"] else np.nan,
            "method": live["method"],
        }
        for name, v in values.items():
            out[name] = v.to_numpy() if isinstance(v, pd.Series) else v
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


def save_forecasts(df: pd.DataFrame, folder: str | Path, month: pd.Period) -> Path:
    """One file per month. A saved forecast is never changed, or marking it would be unfair."""
    path = Path(folder) / f"{month}.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, lineterminator="\n")
    return path


def mark(folder: str | Path, table: pd.DataFrame) -> pd.DataFrame:
    """Compare every saved forecast whose real price is now known. The first one made counts."""
    files = sorted(Path(folder).glob("*.csv"))
    extra = ["actual", "error", "same_price_error", "inside_range"]
    if not files:
        return pd.DataFrame(columns=[*SERIES, *extra])
    saved = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    saved = saved.drop_duplicates([*SERIES, "horizon", "target_month"], keep="first")
    real = food_rows(table).stack().rename("actual").reset_index()
    real["target_month"] = real.pop("month").astype(str)
    out = saved.merge(real, on=[*SERIES, "target_month"], how="inner")
    out["error"] = (out["predicted"] / out["actual"] - 1).abs()
    out["same_price_error"] = (out["price_now"] / out["actual"] - 1).abs()
    out["inside_range"] = out["actual"].between(out["low"], out["high"])
    return out


@dataclass(frozen=True)
class DriftResult:
    score: float
    moved: bool


def drift(table: pd.DataFrame, bins: int = 10) -> DriftResult:
    """Are the last 3 months of price moves unlike the 36 months before them?"""
    log = np.log(food_rows(table).to_numpy(dtype=float))
    moves = np.diff(log, axis=1)

    def flat(part):
        return part[~np.isnan(part)]

    before, recent = flat(moves[:, -39:-3]), flat(moves[:, -3:])
    if not len(before) or not len(recent):
        return DriftResult(float("nan"), False)
    # Many prices do not move at all, so some cut points repeat. Keep each one once.
    cuts = np.unique(np.quantile(before, np.linspace(0, 1, bins + 1)[1:-1]))

    def shares(x):
        counts = np.bincount(np.searchsorted(cuts, x), minlength=len(cuts) + 1)
        return np.maximum(counts / len(x), 1e-4)

    a, b = shares(before), shares(recent)
    score = float(((b - a) * np.log(b / a)).sum())
    return DriftResult(score, score > MOVED)
