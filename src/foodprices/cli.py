"""Run one step: python -m foodprices.cli <step>. DVC runs them in order (see dvc.yaml)."""

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from .check import check
from .config import FIRST_YEAR, HORIZONS, SERIES
from .evaluate import backtest, score
from .fetch import FetchError, fetch_prices
from .models import SETTINGS, SHARE
from .prepare import monthly_table
from .promote import decide, read_champion, write_champion
from .ranges import add_ranges, coverage
from .report import write_report
from .rise import rise_backtest, rise_summary
from .track import drift, make_forecasts, mark, save_forecasts

# Relative on purpose: every step runs from the project folder.
RAW = Path("data/raw/prices.csv")
CHECKED = Path("data/check.json")
ODD = Path("data/odd_prices.csv")
MONTHLY = Path("data/monthly.csv")
SCORES = "reports/scores_h{}.json"
BACKTEST = "data/backtest_h{}.csv"
CHAMPION = Path("live/champion.json")
FORECASTS = Path("live/forecasts")
TRACK = Path("live/track_record.csv")
REPORT = Path("reports/latest.txt")


def stop(message: str) -> None:
    print(f"STOPPED: {message}", file=sys.stderr)
    raise SystemExit(1)


def save(df: pd.DataFrame, path: str | Path, **kwargs) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, lineterminator="\n", **{"index": False, **kwargs})


def write(path: str | Path, text: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8", newline="\n")


def read_table() -> pd.DataFrame:
    table = pd.read_csv(MONTHLY, index_col=SERIES)
    table.columns = pd.PeriodIndex(table.columns, freq="M", name="month")
    return table


def read_scores(h: int) -> dict:
    return json.loads(Path(SCORES.format(h)).read_text(encoding="utf-8"))


def step_new_month(args, today: date) -> None:
    write("params.yaml", f'through: "{pd.Period(today, "M") - 1}"\n')


def step_fetch(args, today: date) -> None:
    month = pd.Period(args.through, "M")
    if month >= pd.Period(today, "M"):
        stop(f"{month} is not finished yet")
    try:
        save(fetch_prices(date(FIRST_YEAR, 1, 1), month.end_time.date()), RAW)
    except FetchError as error:
        stop(str(error))


def step_check(args, today: date) -> None:
    result = check(pd.read_csv(RAW), pd.Period(args.through, "M").end_time.date())
    if not result.ok:
        stop("; ".join(result.errors))
    found = {"newest": str(result.newest), "silent_markets": result.silent_markets}
    write(CHECKED, json.dumps(found, indent=2) + "\n")
    save(result.odd_prices, ODD)


def step_prepare(args, today: date) -> None:
    save(monthly_table(pd.read_csv(RAW)), MONTHLY, index=True)


def step_mark(args, today: date) -> None:
    save(mark(FORECASTS, read_table()), TRACK)


def step_evaluate(args, today: date) -> None:
    h, table = args.horizon, read_table()
    bt = backtest(table, h)
    ranged = add_ranges(bt)
    scores = score(bt)
    scores["coverage"] = {m: coverage(part) for m, part in ranged.groupby("method")}
    rise = rise_summary(rise_backtest(table, h))
    save(bt, BACKTEST.format(h))
    out = {"rise": rise, "methods": scores.round(6).to_dict("index")}
    write(SCORES.format(h), json.dumps(out, indent=2) + "\n")
    log_to_mlflow(h, scores)


def log_to_mlflow(h: int, scores: pd.DataFrame) -> None:
    import mlflow  # slow to load, and only this step needs it

    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    tags = {
        "data_sha256": hashlib.sha256(MONTHLY.read_bytes()).hexdigest(),
        "git_commit": git.stdout.strip() or "unknown",
    }
    mlflow.set_tracking_uri(f"sqlite:///{Path('mlflow.db').resolve().as_posix()}")
    mlflow.set_experiment("food-prices")
    for name, row in scores.iterrows():
        with mlflow.start_run(run_name=f"{name}, {h} months", tags=tags):
            mlflow.log_params({"method": name, "horizon": h, "share": SHARE[name], **SETTINGS})
            mlflow.log_metrics({k: float(v) for k, v in row.dropna().items()})


def step_promote(args, today: date) -> None:
    month = read_table().columns[-1]
    if CHAMPION.exists() and (FORECASTS / f"{month}.csv").exists():
        print(f"The forecasts for {month} are already saved, so what is live stays the same.")
        return
    live, decisions, rise = read_champion(CHAMPION), {}, {}
    for h in HORIZONS:
        found = read_scores(h)
        decisions[h] = decide(pd.DataFrame(found["methods"]).T, live[h]["method"])
        rise[h] = found["rise"]["passes"]
    write_champion(CHAMPION, decisions, rise)


def step_forecast(args, today: date) -> None:
    table, backtests = read_table(), {}
    for h in HORIZONS:
        bt = pd.read_csv(BACKTEST.format(h))
        for column in ("made", "target_month"):
            bt[column] = pd.PeriodIndex(bt[column], freq="M")
        backtests[h] = bt
    df = make_forecasts(table, read_champion(CHAMPION), backtests)
    save_forecasts(df, FORECASTS, table.columns[-1])


def step_report(args, today: date) -> None:
    table = read_table()
    odd = pd.read_csv(ODD)
    text = write_report(
        month=str(table.columns[-1]),
        champion=read_champion(CHAMPION),
        scores={h: pd.DataFrame(read_scores(h)["methods"]).T for h in HORIZONS},
        track=pd.read_csv(TRACK),
        drift=drift(table),
        silent_markets=json.loads(CHECKED.read_text(encoding="utf-8"))["silent_markets"],
        odd_prices=odd[odd["month"].isin([str(m) for m in table.columns[-3:]])],
    )
    write(REPORT, text)


def main(argv: list[str] | None = None, today: date | None = None) -> None:
    parser = argparse.ArgumentParser(prog="foodprices", description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)
    for name, run in {
        "new-month": step_new_month,
        "fetch": step_fetch,
        "check": step_check,
        "prepare": step_prepare,
        "mark": step_mark,
        "evaluate": step_evaluate,
        "promote": step_promote,
        "forecast": step_forecast,
        "report": step_report,
    }.items():
        step = steps.add_parser(name)
        step.set_defaults(run=run)
        if name in ("fetch", "check"):
            step.add_argument("through", help="last month to use, such as 2026-11")
        if name == "evaluate":
            step.add_argument("horizon", type=int, choices=HORIZONS)
    args = parser.parse_args(argv)
    args.run(args, today or date.today())


if __name__ == "__main__":
    main()
