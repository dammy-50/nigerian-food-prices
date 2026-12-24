"""Decide which method is live for each horizon. The simple guess is hard to beat."""

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import HORIZONS
from .models import METHODS

MIN_GAIN = 0.03
MIN_BLOCKS = 3
BLOCKS = [f"block_{i}" for i in range(4)]
NAMES = {
    "same_price": "Simple guess",
    "lgbm": "Model",
    "lgbm_half": "Model, half strength",
}


@dataclass(frozen=True)
class Decision:
    method: str
    reason: str


def decide(scores: pd.DataFrame, champion: str) -> Decision:
    """`scores` has one row per method, all marked on the same months."""
    errors = scores["mape"]
    note = ""
    if champion != "same_price" and errors[champion] > errors["same_price"]:
        note = f"{NAMES[champion]} is now worse than the simple guess, so it was taken off. "
        champion = "same_price"

    passed, failed = [], []
    for name in errors.drop(champion).sort_values().index:
        if name == "same_price":
            continue
        gain = 1 - errors[name] / errors[champion]
        blocks = int((scores.loc[name, BLOCKS] < scores.loc[champion, BLOCKS]).sum())
        facts = f"{NAMES[name]}: error {abs(gain):.1%} {'lower' if gain >= 0 else 'higher'}, "
        facts += f"better in {blocks} of 4 periods"
        ok = errors[name] <= (1 - MIN_GAIN) * errors[champion] and blocks >= MIN_BLOCKS
        (passed if ok else failed).append((name, facts))

    if passed:
        name, facts = passed[0]
        return Decision(name, f"{note}Beat the live method ({NAMES[champion]}). {facts}.")
    detail = "; ".join(facts for _, facts in failed)
    return Decision(champion, f"{note}Nothing beat the live method. {detail}.")


def read_champion(path: str | Path) -> dict[int, dict]:
    """What is live for each horizon. With no file yet, the simple guess is."""
    path = Path(path)
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    out = {}
    for h in HORIZONS:
        entry = {"method": "same_price", "reason": "Starting point.", "rise_on": False}
        entry |= saved.get(str(h), {})
        if entry["method"] not in METHODS:
            raise ValueError(f"unknown method in {path}: {entry['method']}")
        out[h] = entry
    return out


def write_champion(path: str | Path, decisions: dict[int, Decision], rise: dict[int, bool]) -> None:
    out = {
        str(h): {"method": d.method, "reason": d.reason, "rise_on": bool(rise[h])}
        for h, d in decisions.items()
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(out, indent=2) + "\n"
    Path(path).write_text(text, encoding="utf-8", newline="\n")
