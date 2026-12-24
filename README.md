# Nigerian food price forecasting

**This project tries to answer a question many Nigerian families and traders ask: what will food cost in a few months?**

Every month it collects food prices from nine Nigerian markets, works out what each food may cost 1, 3 and 6 months later, and then checks how close its earlier answers were.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dammy-50/nigerian-food-prices/blob/main/notebooks/01_the_whole_story.ipynb) See the charts and run it yourself in your browser. Nothing to install.

## An example

In November 2026, millet sold for about **₦454 per kg** at Dawanau market in Kano. Ask the system about February 2027 and it answers:

| | |
|---|---|
| Best estimate | ₦454 per kg |
| Likely to fall between | ₦313 and ₦640 |
| Chance of a sharp rise (more than 20%) | 45% |

The range matters as much as the estimate. Someone buying millet for a shop can see that ₦454 is only the middle of a wide spread, and plan for a bad month.

## Why food prices?

![Millet prices in Kano and Ibadan from 2018 to 2026](docs/images/millet-prices.png)

At Bodija market in Ibadan, millet went from about ₦320 per kg in early 2023 to over ₦1,000 in 2024. It has since come down to about ₦606. Swings like that make it hard to plan a household budget, a food business or a relief programme. I wanted to find out how much of it can be seen coming.

## How it works, step by step

Think of it as a careful record keeper who does the same job every month:

1. **Collect.** It downloads the latest prices from FEWS NET, an organisation that watches for food shortages around the world.
2. **Check.** It looks for missing or strange prices. If prices are broken or whole months are missing, it stops and asks for help.
3. **Estimate.** Three methods each predict the coming prices.
4. **Compare.** It tests all three on past months, hiding the real price from them until they have answered.
5. **Choose.** A new method is used only if it is clearly better than the one in use now.
6. **Save and mark.** It stores each estimate before the real price is known. When that price arrives, the estimate is marked like an exam script.

A person reads a short report and approves the update each month.

## What I found

**The simplest method won.** It says "the price will stay as it is today". I also trained a computer model to spot patterns in past prices, and it could not clearly beat that.

This is how far off each method was on average, over the last 24 months:

| Looking ahead | "Price stays the same" | Computer model | Half-and-half mix |
|---|---|---|---|
| 1 month | 11.1% | 11.1% | 11.0% |
| 3 months | 22.7% | 23.7% | 22.5% |
| 6 months | 33.4% | 37.2% | 34.2% |

So for a food that costs ₦1,000, a 3-month estimate is off by about ₦230 on average. Half of them are closer than ₦140; a few very bad misses pull the average up.

The mix was a tiny bit better at 1 and 3 months, but too little to trust. I had set the rule before the final tests: a new method must cut the error by at least 3%, and win in at least 3 of 4 six-month periods. None did, so the system uses the simple method. I could have shown off the complicated model anyway, but it would have given people worse answers.

The model was useful for one thing: the chance of a sharp price rise 3 months ahead. It passed that test, only just, so the system shows that number.

![Three-month estimates for Kano millet compared with the real prices](docs/images/forecast-against-real.png)

*Blue is the estimate made three months earlier, the shaded area is the likely range, and orange is the real price. In the middle of 2025 prices fell faster than the range allowed for.*

## What it cannot do

- **Please don't make money decisions with it.** It is a demonstration, and it does not replace advice for farmers, traders or aid agencies.
- **The 6-month ranges are too narrow.** They should contain the real price 8 times out of 10, but managed fewer than 6. The system shows this next to every estimate.
- **It covers nine markets in seven states:** Adamawa, Borno, Kano, Katsina, Oyo, Yobe and Zamfara. Lagos, Kaduna and Abia are missing because their prices stop in January 2025.
- **Two months have no prices at all,** February and March 2025. I left them blank and did not guess, so the "last 24 months" above has 20 or 21 months that could be scored.
- **The real exam has just begun.** The scores above come from past months that I could see while building. The first estimates saved ahead of time were made from November 2026 prices, and none can be marked yet.

## Words you may meet

| Word | What it means here |
|---|---|
| Forecast | An estimate of a future price |
| Model | A computer program that learns patterns from past prices |
| Error | How far an estimate was from the real price |
| Pipeline | The steps above, run in order by the computer |
| MLOps | The work of keeping a model tested, recorded and up to date after it is built |

---

## For developers

The tools behind each job:

| Job | Tool |
|---|---|
| The model (one for all 226 price series; the mix takes half its predicted change) | LightGBM |
| Re-run only what changed, and record which data made which result | DVC |
| Keep a record of experiments (on your own computer; each monthly run on GitHub keeps its own copy for a limited time) | MLflow |
| Tests on every pull request, and a run on the 10th of each month that opens a pull request | GitHub Actions |
| Answer requests | FastAPI in a Docker container |

You need [uv](https://docs.astral.sh/uv/). No API key is required.

```bash
uv sync --all-extras
uv run pytest -n auto     # about a minute, no internet needed
uv run dvc repro          # the whole pipeline, about 2 to 8 minutes
uv run uvicorn --factory foodprices.api:from_environment
```

For the monthly run on GitHub, turn on *Settings > Actions > General > Allow GitHub Actions to create and approve pull requests*, and merge each month's pull request before the 10th of the next. GitHub does not start the usual tests for a pull request made by a workflow, so the monthly run does its own testing first.

Then ask for the example above:

```bash
curl "http://localhost:8000/forecast?market=Kano,%20Dawanau&product=Millet%20(Pearl)&price_type=Retail&months=3"
```

`/markets` lists what you can ask for, `/track-record` shows how past forecasts did, and `/docs` lets you try everything in a browser.

The likely ranges aim to hold 80% of real prices. For the live method they held 82% at 1 month, 77% at 3 and 57% at 6. The sharp-rise chance beat each food's usual rate by 3.4% at 3 months (Brier score, 3% needed) and failed at 1 and 6 months, where it is hidden. The model's scores change very slightly from one computer to another (on Google Colab its 3-month error was 4.4% worse than the simple guess, against 4.2% here). The decision was the same on all three I tried. Prices in different markets tend to jump together, so 226 series are far fewer than 226 separate tests.

| Path | What it holds |
|---|---|
| [`notebooks/`](notebooks/01_the_whole_story.ipynb) | The whole story with charts, already run |
| `src/foodprices/` | One small file per step |
| `tests/` | Tests, including one that proves the model never sees future prices |
| `live/` | What is in use now, the saved forecasts and their marks |
| [`reports/`](reports/latest.txt) | The latest monthly report and test scores |
| `docs/` | The design and build plan, written before the code |

## Credit

Built by Abdulazeez Sodiq Adedamola (DeeNexus). Prices come from [FEWS NET](https://fews.net), the Famine Early Warning Systems Network. The code is under the [MIT licence](LICENSE), which does not cover the price data.
