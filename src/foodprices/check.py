"""Look for broken data before anything is built on it."""

from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from .config import COLUMNS, FUELS, LIVESTOCK, SERIES, STALE_DAYS, STATES

BIG_JUMP = 3  # times higher, or lower, than the month before


@dataclass
class CheckResult:
    """`errors` stop the run. Odd prices and silent markets are only reported."""

    errors: list[str] = field(default_factory=list)
    odd_prices: pd.DataFrame = field(default_factory=pd.DataFrame)
    silent_markets: list[str] = field(default_factory=list)
    newest: date | None = None

    @property
    def ok(self) -> bool:
        return not self.errors


def check(df: pd.DataFrame, today: date) -> CheckResult:
    missing = [c for c in COLUMNS if c not in df]
    if missing:
        return CheckResult([f"missing columns: {', '.join(missing)}"])

    df = df[df["admin_1"].isin(STATES) & ~df["product"].isin(LIVESTOCK)]
    if df.empty:
        return CheckResult(["no prices for any of the seven states"])

    errors = []
    names = [c for c in SERIES if c != "product_source"]  # a blank source is allowed
    if blanks := int(df[names].isna().any(axis=1).sum()):
        errors.append(f"{blanks} rows have no market, food, price type or unit")
    values = pd.to_numeric(df["value"], errors="coerce")
    if bad := int((~(values > 0)).sum()):
        errors.append(f"{bad} prices are zero, negative or not a number")
    dates = pd.to_datetime(df["period_date"], errors="coerce")
    if bad := int(dates.isna().sum()):
        errors.append(f"{bad} dates cannot be read")
    if errors:
        return CheckResult(errors)

    newest = dates.max().date()
    if newest > today:
        errors.append(f"prices are dated in the future ({newest})")
    if (today - newest).days > STALE_DAYS:
        errors.append(f"the newest price is from {newest}, over {STALE_DAYS} days ago")

    df = df.assign(value=values, month=dates.dt.to_period("M"))
    return CheckResult(errors, _odd_prices(df), _silent_markets(df), newest)


def _odd_prices(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values([*SERIES, "month"])
    before = df.groupby(SERIES, dropna=False)[["value", "month"]].shift()
    ratio = df["value"] / before["value"]
    next_month = df["month"] == before["month"] + 1
    odd = next_month & ((ratio > BIG_JUMP) | (ratio < 1 / BIG_JUMP))
    out = df.assign(previous=before["value"])[odd]
    return out.sort_values("month")[[*SERIES, "month", "previous", "value"]]


def _silent_markets(df: pd.DataFrame) -> list[str]:
    """Markets with no price in the last 2 months, but some in the year before that."""
    last = df[~df["product"].isin(FUELS)].groupby("market")["month"].max()
    newest = df["month"].max()
    return sorted(last[(last < newest - 1) & (last >= newest - 13)].index)
