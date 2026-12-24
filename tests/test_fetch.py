from datetime import date

import httpx
import pandas as pd
import pytest

from foodprices.config import COLUMNS
from foodprices.fetch import FetchError, combine, fetch_prices

ROW = ["Kano", "Kano, Dawanau", "Millet (Pearl)", "Wholesale", "100_kg", "Local"]


def frame(day, value):
    return pd.DataFrame([[*ROW, day, value]], columns=COLUMNS)


def client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_combine_keeps_latest_value_for_a_corrected_price():
    out = combine([frame("2024-01-31", 100), frame("2024-01-31", 120)])
    assert out["value"].tolist() == [120]


def test_combine_drops_months_with_no_price():
    assert combine([frame("2024-01-31", 100), frame("2024-02-29", None)]).shape[0] == 1


def test_fetch_asks_for_nigeria_in_two_year_chunks():
    calls = []

    def handler(request):
        calls.append(dict(request.url.params))
        body = frame(calls[-1]["end_date"], 5).to_csv(index=False)
        return httpx.Response(200, text=body)

    out = fetch_prices(date(2008, 1, 1), date(2011, 12, 31), client(handler))
    assert {(c["start_date"], c["end_date"]) for c in calls} == {
        ("2008-01-01", "2009-12-31"),
        ("2010-01-01", "2011-12-31"),
    }
    assert all(c["country_code"] == "NG" and c["format"] == "csv" for c in calls)
    assert len(out) == 2


def test_fetch_raises_after_three_failed_tries():
    calls, waits = [], []

    def handler(request):
        calls.append(1)
        return httpx.Response(500)

    with pytest.raises(FetchError):
        fetch_prices(date(2024, 1, 1), date(2024, 1, 31), client(handler), sleep=waits.append)
    assert len(calls) == 3
    assert waits == [5, 20]


def test_a_web_page_instead_of_prices_is_a_fetch_error():
    page = client(lambda r: httpx.Response(200, text="<html>Maintenance</html>"))
    with pytest.raises(FetchError):
        fetch_prices(date(2024, 1, 1), date(2024, 1, 31), page, sleep=lambda s: None)


def test_an_empty_reply_for_past_years_is_a_fetch_error():
    def handler(request):
        end = request.url.params["end_date"]
        body = frame(end, None if end == "2009-12-31" else 5)
        return httpx.Response(200, text=body.to_csv(index=False))

    with pytest.raises(FetchError, match="2008"):
        fetch_prices(date(2008, 1, 1), date(2011, 12, 31), client(handler), sleep=lambda s: None)


def test_the_newest_years_may_have_no_prices_yet():
    def handler(request):
        end = request.url.params["end_date"]
        body = frame(end, 5 if end == "2009-12-31" else None)
        return httpx.Response(200, text=body.to_csv(index=False))

    assert len(fetch_prices(date(2008, 1, 1), date(2010, 1, 31), client(handler))) == 1
