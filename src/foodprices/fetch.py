"""Download Nigerian market prices from FEWS NET."""

import io
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import httpx
import pandas as pd

from .config import COLUMNS, SERIES, URL

WAITS = (5, 20)  # seconds between tries


class FetchError(Exception):
    """FEWS NET could not be reached, or did not send prices."""


def combine(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Join downloads. When a price was corrected, the later download wins."""
    df = pd.concat(frames, ignore_index=True)
    df = df[[c for c in COLUMNS if c in df]].dropna(subset=["value"])
    keys = [c for c in [*SERIES, "period_date"] if c in df]
    return df.drop_duplicates(keys, keep="last").sort_values(keys, ignore_index=True)


def fetch_prices(
    start: date,
    end: date,
    client: httpx.Client | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """Every Nigerian price from start to end, asked for two years at a time."""
    chunks = [
        (max(start, date(y, 1, 1)), min(end, date(y + 1, 12, 31)))
        for y in range(start.year, end.year + 1, 2)
    ]
    own = client is None
    client = client or httpx.Client(timeout=90, follow_redirects=True)
    try:
        with ThreadPoolExecutor(3) as pool:
            return combine(
                list(pool.map(lambda c: _chunk(client, *c, sleep, c == chunks[-1]), chunks))
            )
    finally:
        if own:
            client.close()


def _chunk(client: httpx.Client, start: date, end: date, sleep, may_be_empty) -> pd.DataFrame:
    """One download. Only the newest years may have no prices, because they can come late."""
    params = {
        "country_code": "NG",
        "format": "csv",
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
    }
    for wait in (*WAITS, None):
        try:
            reply = client.get(URL, params=params)
            reply.raise_for_status()
            df = pd.read_csv(io.BytesIO(reply.content), encoding="utf-8-sig", low_memory=False)
            if "value" not in df:
                raise ValueError("the reply has no 'value' column")
            if not may_be_empty and df["value"].isna().all():
                raise ValueError("the reply has no prices")
            return df
        except (httpx.HTTPError, ValueError) as error:
            if wait is None:
                raise FetchError(f"FEWS NET, {start} to {end}: {error}") from error
            sleep(wait)
    raise AssertionError("unreachable")
