"""The monthly report, written for a person."""

import math

import pandas as pd

from .config import HORIZONS
from .promote import NAMES
from .track import DriftResult

LOW_COVERAGE = 0.75


def ahead(h: int) -> str:
    return "1 month ahead" if h == 1 else f"{h} months ahead"


def write_report(
    month: str,
    champion: dict[int, dict],
    scores: dict[int, pd.DataFrame],
    track: pd.DataFrame,
    drift: DriftResult,
    silent_markets: list[str],
    odd_prices: pd.DataFrame,
) -> str:
    lines = [f"FOOD PRICE FORECASTS: PRICES UP TO {month}", ""]

    lines += ["1. WHAT IS LIVE", ""]
    for h in HORIZONS:
        live = champion[h]
        lines.append(f"{ahead(h)}: {NAMES[live['method']]}")
        if live["method"] == "same_price":
            lines.append("  The simple guess stays live: the price is forecast to stay the same.")
        lines.append(f"  Why: {live['reason']}")
        shown = "shown" if live["rise_on"] else "hidden, because it did not pass its test"
        lines += [f"  Chance of a sharp rise: {shown}.", ""]

    lines += ["2. TEST SCORES, LAST 24 MONTHS", ""]
    lines.append("Average error, and how often the real price landed inside the 80% range.")
    for h in HORIZONS:
        lines += ["", ahead(h)]
        for name, s in scores[h].sort_values("mape").iterrows():
            lines.append(
                f"  {NAMES[name]:<22}{s['mape']:6.1%} error  {s['coverage']:4.0%} in range"
            )
        held = scores[h].loc[champion[h]["method"], "coverage"]
        if held < LOW_COVERAGE:
            lines.append(f"  Warning: these ranges were too narrow. They held {held:.0%}, not 80%.")

    lines += ["", "3. LIVE FORECASTS MARKED SO FAR", ""]
    if track.empty:
        lines.append("None yet. The first forecasts are waiting for their real prices.")
    for h, t in track.groupby("horizon") if len(track) else ():
        lines.append(
            f"{ahead(h)}: {t['error'].mean():.1%} error over {len(t)} forecasts. "
            f"Simple guess: {t['same_price_error'].mean():.1%}. "
            f"In range: {t['inside_range'].mean():.0%}."
        )

    lines += ["", "4. THE DATA", ""]
    if math.isnan(drift.score):
        lines.append("Too few prices to say whether recent price moves are unusual.")
    elif drift.moved:
        lines.append(f"Recent price moves are unusual (score {drift.score:.2f}, limit 0.25).")
        lines.append("Treat the forecasts with extra care.")
    else:
        lines.append(f"Recent price moves look normal (score {drift.score:.2f}, limit 0.25).")
    silent = ", ".join(silent_markets) or "none"
    lines.append(f"Markets with no price in the last 2 months: {silent}.")
    lines.append(f"Odd prices in the last 3 months, to check by eye: {len(odd_prices)}.")
    for p in odd_prices.itertuples():
        lines.append(
            f"  {p.month}  {p.market}, {p.product}, per {p.unit}: "
            f"{p.previous:,.0f} then {p.value:,.0f} naira"
        )
    lines += ["", "Prices: FEWS NET (Famine Early Warning Systems Network), fews.net."]
    return "\n".join(lines) + "\n"
