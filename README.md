# Nigerian food price forecasting

What will millet cost in Kano in three months, and how sure can we be?

This project forecasts food prices 1, 3 and 6 months ahead for nine markets in seven Nigerian states. It collects new prices, tests its own models every month, and refuses to use one that has not earned its place.

So far, none has. The best forecast for all three time spans is still "the price stays the same", and that is what the system uses.

## Results

I tested three methods on the last 24 months of prices (December 2024 to November 2026). Each forecast used only what was known on the day it was made.

| Months ahead | Simple guess (same price) | Model | Model, half strength | Live now |
|---|---|---|---|---|
| 1 | 11.1% error | 11.1% | 11.0% | Simple guess |
| 3 | 22.7% error | 23.7% | 22.5% | Simple guess |
| 6 | 33.4% error | 37.2% | 34.2% | Simple guess |

The model is LightGBM, trained on all the markets together. The half-strength version takes only half of the price move that the model expects.

Each forecast also comes with a price range that should hold the real price 80% of the time. For the simple guess, the ranges held 82% of the time at 1 month, 77% at 3 months and only 57% at 6 months. Prices shot up in 2023 and 2024 and then fell in 2025, and the ranges had learned from the rise. I tried giving them more years of past mistakes to learn from, which did not fix it. The API returns this tested share with every forecast, so nobody has to take "80%" on trust.

One model did pass. At 3 months ahead, the chance of a sharp rise (more than 20%) was 3.4% more accurate than each food's usual rate, just over the 3% it needed. It failed at 1 and 6 months, so it is hidden there.

## The rule for going live

A new model replaces the live method only if both of these are true:

- its average error is at least 3% lower
- it does better in at least 3 of the 4 six-month periods

If a live model later becomes worse than the simple guess, it is taken off. The rule was written down before the final tests, and the list of methods is fixed, so no model can win by being one of a hundred tries.

## How it works

```mermaid
flowchart LR
    A[Fetch prices] --> B[Check them] --> C[Monthly table]
    C --> D[Test each method]
    D --> E{Good enough<br/>to go live?}
    E --> F[Save forecasts] --> G[API]
    E --> H[Report]
    C --> I[Mark old forecasts] --> H
```

| Job | Tool |
|---|---|
| Re-run only what changed, and record which data made which result | DVC |
| Keep a record of every experiment | MLflow |
| Tests on every pull request, plus a run on the 10th of each month | GitHub Actions |
| Answer requests | FastAPI in a Docker container |

The monthly run opens a pull request with a [plain-English report](reports/latest.txt). A person reads it and merges it. If FEWS NET is down or the data looks broken, the run stops, opens an issue and leaves the live forecasts alone.

Forecasts are saved before the real prices exist and are never changed afterwards. When the real prices arrive, each one is marked against them, next to the simple guess.

## Run it

You need [uv](https://docs.astral.sh/uv/). No API key is required.

```bash
uv sync --all-extras
uv run pytest -n auto     # about a minute, no internet needed
uv run dvc repro          # the whole pipeline, about 8 minutes
uv run uvicorn --factory foodprices.api:from_environment
```

Then ask for a forecast:

```bash
curl "http://localhost:8000/forecast?market=Kano,%20Dawanau&product=Millet%20(Pearl)&price_type=Retail&months=3"
```

`/markets` lists what you can ask for, `/track-record` shows how past forecasts did, and `/docs` lets you try everything in a browser.

The [notebook](notebooks/01_the_whole_story.ipynb) tells the same story with charts.

## What to know before trusting it

- **These are practice scores.** I looked at the same 24 months while building the project. The fair exam is the live record, which starts with the forecasts saved from November 2026 prices and has nothing marked yet.
- **Two months are missing.** FEWS NET has no prices for February and March 2025. Gaps are left as gaps, so the first six-month period rests on fewer months than the others.
- **Not every state is covered.** Lagos, Kaduna and Abia are left out because their prices stop in January 2025.
- **Errors move together.** When prices jump, they jump in most markets at once, so 226 price series are far fewer than 226 separate tests.
- **It is a demonstration.** Please don't use it to advise farmers, traders or aid agencies.

## Where things are

| Path | What it holds |
|---|---|
| `src/foodprices/` | One small file per step |
| `tests/` | Tests, including one that proves the model never sees future prices |
| `live/` | What is live, the saved forecasts and their marks |
| `reports/` | The latest report and test scores |
| `docs/` | The design and build plan, written before the code |

## Credit

Prices come from [FEWS NET](https://fews.net), the Famine Early Warning Systems Network. The code is under the [MIT licence](LICENSE), which does not cover the price data.
