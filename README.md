# India Air Watch

[![CI](https://github.com/Anny-chan/India-air-watch/actions/workflows/ci.yml/badge.svg)](https://github.com/Anny-chan/India-air-watch/actions/workflows/ci.yml)

Daily PM2.5 forecasts for **Kolkata, Delhi and Bengaluru**, written into a public record every
morning, before the day's measured value exists, and then scored against what the monitors measured.

**Dashboard:** <https://anny-chan.github.io/India-air-watch/> ·
[forecast record](ledger/forecasts.csv) · [design decisions](docs/DECISIONS.md)

## What it does

Every morning, a GitHub Actions workflow:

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

- **No peeking.** A forecast issued on the morning of day D uses readings up to the end of D−1 and
  the weather forecast available that morning. The training table is built so that this holds by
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
    QC --> FEAT["Features<br/>only what was known that morning"]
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
  time, trained each morning on days whose outcome is known, on log(1 + PM2.5). If no live weather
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

<!-- results:start -->
Real accuracy numbers appear on the dashboard (section *How accurate is it?*) once the first
backtest on real data has run. This README states none until then, because the point of the
project is that every number can be traced to a recorded forecast and a measured value.
<!-- results:end -->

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
   then `Daily forecast` with *force_backtest* ticked. After that it runs every morning at about
   09:10 IST.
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

- A handful of monitors stand in for a whole city, and a city mean is not what a person breathes on
  their street.
- The weather forecast used live is a little fresher than the archived forecasts the model learned
  from. This should make live forecasts slightly better, not worse, and the live record shows
  whether it does.
- Delhi in winter and the days around Diwali are hard to forecast. The Diwali dates in
  `config.yaml` must be kept up to date by hand.
- If the newest complete day of readings is more than three days old, a city's forecasts stop
  instead of being issued from stale data.
- The Bengali and Hindi advice comes from templates or a language model and can contain mistakes.
- This is a learning project, not official guidance. For health decisions use the CPCB and IMD.

## Built with AI assistance

This project was developed with an AI coding assistant (Claude, by Anthropic). The design
decisions, the tests and the way the evaluation is organised are written down in
[`docs/DECISIONS.md`](docs/DECISIONS.md) so that they can be checked rather than taken on trust.
