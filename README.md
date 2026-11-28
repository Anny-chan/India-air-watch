# India Air Watch

[![CI](https://github.com/Anny-chan/India-air-watch/actions/workflows/ci.yml/badge.svg)](https://github.com/Anny-chan/India-air-watch/actions/workflows/ci.yml)

Daily PM2.5 forecasts for **Kolkata, Delhi and Bengaluru**, written into a public record once a
day, before the day's measured value exists, and then scored against what the monitors measured.

**Dashboard:** <https://anny-chan.github.io/India-air-watch/> ·
[forecast record](ledger/forecasts.csv) · [design decisions](docs/DECISIONS.md)

![The dashboard on 28 November 2026, the day of the first live forecast: Kolkata and Delhi, today, tomorrow and the day after, each with the range the value should fall in on 4 days out of 5](docs/dashboard-forecast.png)

## What it does

Once a day (scheduled for 09:10 IST; GitHub can start it hours late), a GitHub Actions workflow:

1. downloads the newest hourly PM2.5 readings from [OpenAQ](https://openaq.org) and weather from
   [Open-Meteo](https://open-meteo.com);
2. scores the forecasts it made earlier, now that the real values are in;
3. forecasts the daily average PM2.5 for **today, tomorrow and the day after**, each with an 80%
   range, and writes them into [`ledger/forecasts.csv`](ledger/forecasts.csv);
4. writes a short health notice for each city in English, Bengali and Hindi, from a template or
   from a language model whose output is checked against the forecast numbers first;
5. checks its own health, commits the data, and publishes the dashboard.

Nothing is forecast by hand and nothing is edited afterwards. The commit history shows when every
forecast was saved.

## The idea that shapes the project: an honest evaluation

Most forecasting projects are scored on a random split of old data, which lets the future leak
into training and flatters the model. Here the evaluation is the product:

- **No peeking.** A forecast issued on day D uses readings up to the end of D−1 and
  the weather forecast available when it is issued. The training table is built so that this holds by
  construction, the models are trained only on days that had finished by then, and the tests
  destroy all data from D onwards and check that the forecast for D does not change.
- **Written down first.** Forecasts go into an append-only ledger, before the day's measured value
  exists. Re-running a day keeps the first forecast. The measured value is added two days later,
  once late readings have arrived.
- **Beat the simple guesses or don't claim anything.** Every forecast is compared with yesterday's
  value repeated, the usual value for the time of year, a linear model, and the Copernicus (CAMS)
  atmosphere model rescaled to the local level. Skill comes with a 95% interval from a block
  bootstrap, because neighbouring days are not independent.
- **Ranges that mean something.** Quantile forecasts are widened or narrowed using the model's own
  recent out-of-sample misses (conformalized quantile regression), and the dashboard reports how
  often the 80% range really held.

## How it works

```mermaid
flowchart LR
    OAQ["OpenAQ<br/>hourly PM2.5 from monitors"] --> QC["Quality control<br/>one city series per day"]
    OM["Open-Meteo<br/>archived and live weather"] --> FEAT
    CAMS["CAMS model<br/>via Open-Meteo"] --> SCORE
    QC --> FEAT["Features<br/>only what was known when it was issued"]
    FEAT --> MODEL["Quantile gradient boosting<br/>plus conformal ranges"]
    MODEL --> LEDGER[("ledger/forecasts.csv<br/>append-only")]
    QC --> OUT[("ledger/outcomes.csv<br/>added two days later")]
    LEDGER --> SCORE["Scoring against<br/>the baselines"]
    OUT --> SCORE
    MODEL --> ADV["Advice in EN, BN, HI<br/>template or checked LLM"]
    SCORE --> SITE["Dashboard<br/>GitHub Pages"]
    ADV --> SITE
```

- **Data.** Hourly readings from reference-grade monitors within 20 to 25 km of each city centre
  are cleaned (impossible values, stuck instruments, hours with too few stations) and combined into
  one daily average. The target is the CPCB-style 24-hour mean, so it falls straight into the
  official bands: Good, Satisfactory, Moderate, Poor, Very Poor, Severe.
- **Features.** Recent PM2.5 (lags, rolling means, trend), the calendar (season, weekday, days from
  Diwali) and nine weather summaries. Training uses the weather forecasts that were archived 24, 48
  or 72 hours ahead, so the model learns from the kind of input it will really get.
- **Model.** One gradient-boosted quantile model (10th, 50th, 90th percentile) per city and lead
  time, trained each day on days whose outcome is known, on log(1 + PM2.5). If no live weather
  forecast is available it falls back to a model without weather and says so.
- **Backtest.** Once a week the past is replayed day by day with the same rules, retraining every
  30 days. This produces the skill numbers and the data that calibrate the ranges.
- **Advice.** Numbers always come from the forecast. A language model, if one is configured, only
  chooses the words, and its text is published only if every number, band name and city name checks
  out; otherwise the template text is used.
- **Operations.** Failures of one city or one provider do not stop the others. The run fails
  loudly (GitHub e-mails the owner) when something is wrong, and the dashboard shows a data health
  section and a warning when its forecasts are out of date.

The reasoning behind each choice is in [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Results

The first replay on real data, run on 28 November 2026. The model settings in
[`config.yaml`](config.yaml) were written before any real data had been downloaded and were not
changed after seeing these numbers (`git log -p config.yaml` shows it). The history is short (see
the limitations), so the first 365 days are used only for training and the replay tests the months
after that. Where an interval includes zero, nine months of data cannot tell the model apart from
the simple guess.

![How much smaller the model's typical miss is than yesterday's value repeated, with 95% intervals; a hollow dot means the interval includes zero](docs/dashboard-accuracy.png)

<!-- results:start -->
Replay of the past, 2026-02-21 to 2026-11-27. The model is retrained every 30 days on days that had finished, and the first 365 days of data are used for training only. Typical miss = mean absolute error in µg/m³ (smaller is better).

- The boosted model's typical miss was smaller than yesterday's value repeated in 9 of 9 city and forecast-day combinations; its 95% interval was entirely above zero in 3 of them.
- The linear model's typical miss was smaller than the boosted model's in 6 of 9.
- The 80% ranges held on 74% to 79% of the days (the aim is 80%).
- The weather forecast lowered the typical miss in 9 of 9, with a 95% interval entirely above zero in 9.
- The replay has no days in December or January, when PM2.5 in north India is usually highest, so these numbers say little about the winter smog.

**How big is the typical miss, and is it better than yesterday's value?**

| City | Forecast for | Days tested | Boosted model | Yesterday repeated | Usual for the season | Linear model | Better than yesterday (95% interval) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Kolkata | today | 253 | 5.2 | 6.2 | 11.4 | 6.0 | +16% (-2% to +28%) |
| Kolkata | tomorrow | 247 | 7.2 | 9.2 | 11.3 | 7.2 | +22% (+8% to +31%) |
| Kolkata | the day after | 243 | 7.9 | 11.2 | 11.1 | 7.6 | +29% (+13% to +38%) |
| Delhi | today | 254 | 10.4 | 13.0 | 20.0 | 11.3 | +20% (+12% to +30%) |
| Delhi | tomorrow | 249 | 16.0 | 17.0 | 19.9 | 14.2 | +6% (-9% to +24%) |
| Delhi | the day after | 245 | 16.9 | 19.1 | 19.5 | 14.7 | +11% (0% to +28%) |
| Bengaluru | today | 253 | 3.7 | 4.1 | 8.3 | 3.6 | +10% (-10% to +21%) |
| Bengaluru | tomorrow | 247 | 5.4 | 5.9 | 8.3 | 4.8 | +9% (-19% to +23%) |
| Bengaluru | the day after | 243 | 5.8 | 7.0 | 8.4 | 5.8 | +17% (-10% to +30%) |

**Do the 80% ranges hold, and is the air-quality band right?**

| City | Forecast for | 80% range held | Average width (µg/m³) | Band right (model) | Band right (yesterday repeated) | Band right or one off (model) |
| --- | --- | --- | --- | --- | --- | --- |
| Kolkata | today | 76% | 15.9 | 80% | 77% | 100% |
| Kolkata | tomorrow | 77% | 22.5 | 71% | 65% | 100% |
| Kolkata | the day after | 77% | 26.8 | 67% | 60% | 100% |
| Delhi | today | 78% | 34.1 | 71% | 65% | 100% |
| Delhi | tomorrow | 74% | 40.5 | 60% | 54% | 98% |
| Delhi | the day after | 75% | 48.1 | 52% | 49% | 98% |
| Bengaluru | today | 79% | 11.7 | 93% | 91% | 100% |
| Bengaluru | tomorrow | 78% | 15.2 | 89% | 85% | 100% |
| Bengaluru | the day after | 79% | 16.8 | 88% | 83% | 100% |

**Does the weather forecast help?** (typical miss without it, with it, and the difference with a 95% interval; a positive difference means it helped)

| City | Forecast for | Without weather | With weather | Difference |
| --- | --- | --- | --- | --- |
| Kolkata | today | 5.9 | 5.2 | +0.7 (+0.2 to +1.2) |
| Kolkata | tomorrow | 9.3 | 7.2 | +2.2 (+1.1 to +3.2) |
| Kolkata | the day after | 11.0 | 7.9 | +3.1 (+1.1 to +5.2) |
| Delhi | today | 11.6 | 10.4 | +1.2 (+0.4 to +2.0) |
| Delhi | tomorrow | 19.1 | 16.0 | +3.0 (+1.8 to +4.5) |
| Delhi | the day after | 19.7 | 16.9 | +2.9 (+0.8 to +5.5) |
| Bengaluru | today | 4.2 | 3.7 | +0.5 (+0.2 to +0.8) |
| Bengaluru | tomorrow | 6.4 | 5.4 | +1.0 (+0.3 to +1.8) |
| Bengaluru | the day after | 7.5 | 5.8 | +1.7 (+0.8 to +2.5) |

Copied from `reports/backtest/summary.json` (written 2026-11-28 13:50 IST) by `scripts/readme_results.py`. Intervals come from a block bootstrap over runs of consecutive days.
<!-- results:end -->

The replay runs again every week and the dashboard shows the newest numbers. This table is a
snapshot: run `python scripts/readme_results.py` and commit to refresh it.

## Run it yourself

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

export OPENAQ_API_KEY=...        # free: https://explore.openaq.org/register
python -m airwatch discover      # which PM2.5 monitors are around each city
python -m airwatch ingest        # download history; stops and resumes when the hourly limit is reached
python -m airwatch daily         # download, score, forecast, advice, health check
python -m airwatch site          # build the dashboard into site/ and open site/index.html

pytest                           # the tests need no network and no keys
pytest -m leakage -vv            # only the "no peeking" tests, listed by name (about 15 seconds)
python scripts/make_demo.py      # no keys either: a made-up city, a labelled demo dashboard
                                 # in scratch/site_demo/index.html (about a minute)
python scripts/readme_results.py # copy the backtest numbers into this README's Results section
```

Other commands: `backtest`, `forecast`, `status`, `check-status`, `probe` (call every real endpoint
once and save the raw answers). `python -m airwatch --help` lists them.

## Run your own copy on GitHub

1. **Create a public repository** and push this code to it.
2. **OpenAQ key.** Register at <https://explore.openaq.org/register>, then add the key as a
   repository secret named `OPENAQ_API_KEY` (*Settings → Secrets and variables → Actions*).
3. **GitHub Pages.** *Settings → Pages → Build and deployment → Source: GitHub Actions.*
4. **First runs** (*Actions* tab, *Run workflow*): `Probe the real services` (checks that every
   endpoint answers as expected), then `Download the history` (continues by itself until done),
   then `Daily forecast` with *force_backtest* ticked. After that it is scheduled for 09:10 IST every
   day; GitHub can start scheduled runs hours late, so each forecast records the time it was really
   issued, and the dashboard shows it.
5. **Optional, wording of the advice.** Add a secret `LLM_API_KEY` (for example a free Groq or
   Google Gemini key) and, if you do not use Groq, the variables `LLM_BASE_URL` and `LLM_MODEL`.
   Without a key the advice is written from templates.

Everything about the cities, the models and the thresholds is in [`config.yaml`](config.yaml).
Add the next Diwali dates there when they are announced; the health check warns before they run out.

## Project layout

```
config.yaml            cities, limits, model settings
src/airwatch/
  openaq.py, openmeteo.py, http.py     data providers, rate limits, retries
  qc.py, ingest.py, store.py           cleaning, incremental download, CSV/JSON storage
  features.py, weather.py, dataset.py  the "no peeking" training tables
  models.py, calibration.py            quantile model, baselines, conformal ranges
  backtest.py, metrics.py              replaying the past, skill with block-bootstrap intervals
  forecast.py, ledger.py, naqi.py      today's forecasts, the append-only record, CPCB bands
  advisory.py, llm.py                  advice text and its checker
  pipeline.py, monitor.py, cli.py      the daily run, health checks, command line
  site.py, assets/                     the dashboard (one self-contained page)
data/  ledger/  reports/               everything the pipeline stores, as plain CSV and JSON
scripts/                               make_demo.py (offline demo), commit_data.sh (used by workflows)
tests/                                 offline tests with fake providers and a synthetic city
.github/workflows/                     CI, daily run, history download, probe
```

## Data sources and licences

- **Air quality readings:** [OpenAQ](https://openaq.org), which republishes data from the
  monitoring networks that publish through it. Credit goes to OpenAQ and those networks; each
  provider's terms apply (<https://docs.openaq.org/about/terms>). API keys are personal and must
  not be shared.
- **Weather and CAMS:** [Open-Meteo](https://open-meteo.com), data under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the free API is for non-commercial
  use. The atmosphere model contains modified Copernicus Atmosphere Monitoring Service information.
- **Code:** MIT licence ([`LICENSE`](LICENSE)).

## Limitations

- **Short history, and no winter in the replay.** Most of the old PM2.5 sensors at the CPCB
  stations stop in 2022 and the new ones start on 19 February 2025, so the city series begin
  there. The first replay therefore tests on 21 February to 27 November 2026: monsoon, autumn
  and Diwali, but no December or January, when PM2.5 in north India is highest. The numbers say
  little about winter; the live forecast record will.
- **A linear model is a strong rival.** In the first replay it had the smaller typical miss in 6
  of the 9 city and forecast-day combinations (the table above has the details). The boosted model
  is kept because the 80% ranges are built from its quantiles, and because winter may need what a
  linear model cannot do. That is a hypothesis, which the winter data will test.
- **The 80% ranges were a little too narrow** in the first replay (they held on 74% to 79% of the
  days). The calibration only looks back 180 days.
- **A city number is an average over many monitors, some outside the city.** Monitors within 20 km
  of the centre are used, and within 25 km for Delhi, which brings in 11 of Delhi's 49 monitors
  from Noida, Ghaziabad, Gurugram and Faridabad, and three of Kolkata's from Howrah. A city mean
  is not what a person breathes on their street.
- **The source feed has gaps.** About 7% of the days in each city's history (46 to 48 of 647) have
  no usable value, and 46 of them are the same days in all three cities (for example 11 to 20
  January 2026), so they come from the data feed, not from single monitors.
- The weather forecast used live is a little fresher than the archived forecasts the model learned
  from. This should make live forecasts slightly better, not worse, and the live record shows
  whether it does.
- Delhi in winter and the days around Diwali are hard to forecast. The Diwali dates in
  `config.yaml` must be kept up to date by hand.
- If the newest complete day of readings is more than three days old, a city's forecasts stop
  instead of being issued from stale data.
- The Bengali and Hindi advice comes from templates or a language model, has not yet been
  proofread by a native speaker, and can contain mistakes.
- This is a learning project, not official guidance. For health decisions use the CPCB and IMD.

## Built with AI assistance

This project was developed with an AI coding assistant (Claude, by Anthropic). The design
decisions, the tests and the way the evaluation is organised are written down in
[`docs/DECISIONS.md`](docs/DECISIONS.md) so that they can be checked rather than taken on trust.
