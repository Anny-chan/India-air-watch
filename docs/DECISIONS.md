# Design decisions

Each entry says what was decided, why, what was rejected, and what it costs. Where a choice could
be wrong, it says how the project would show it.

## 1. What is forecast: the daily mean over the city's monitors

**Decision.** The target is the 24-hour mean PM2.5 (µg/m³) for a calendar day in IST, averaged over
the reference-grade monitors within 20 to 25 km of the city centre (`config.yaml`).

**Why.** India's air quality bands (CPCB) and its 24-hour standard are defined on 24-hour means, so
forecasts and measurements fall straight into the official bands. Averaging over several monitors
keeps one broken instrument from setting the target.

**Quality control** (`qc.py`) is short and every removal is counted and shown on the dashboard:
values at or below zero, values above 1,000 µg/m³, and a value repeated for 12 hours in a row
(stuck instrument) are dropped. An hour needs a minimum number of reporting stations per city, and
a day needs 18 of its 24 hours.

**Rejected.** Hourly forecasts (more noise, no official band to compare with), forecasting each
station separately (sparse, unstable), low-cost sensors (uncalibrated).

## 2. No peeking: leakage is prevented in the table, not by discipline

**Decision.** A row of the training table is a *morning* (the issue date D). Its target is the mean
of day D + lead. PM2.5 features use only days before D (`shift(1)` before every rolling window).
Weather features of the target day come from the forecast that was archived 24, 48 or 72 hours
before it (Open-Meteo's Previous Runs data), so they existed on the morning of D. Calendar
features depend only on the date.

**Why.** A random train/test split of daily data leaks through autocorrelation, and training on
weather *analyses* (what really happened) instead of weather *forecasts* leaks the future into the
inputs. Either makes a model look better than it will be.

**Guards, three layers deep** (`dataset.py`, `backtest.py`, `forecast.py`):

1. The table itself only looks backwards.
2. Training rows must have `target_date < issue_date` (an embargo): for lead 2, the newest usable
   training row was issued three days before the morning being forecast.
3. In production the data from the issue day onward is hidden before features are built.

`tests/test_features.py` and `tests/test_forecast.py` destroy everything from D onwards and check
that the forecast for D does not change. All the tests that guard this are marked, so
`pytest -m leakage -vv` runs just them and lists them by name. Removing the embargo or the production masking alone
leaves the tests green (the other still holds); removing both fails the two leak tests. That is
deliberate defence in depth, and the check was done by deliberately breaking the code.

**Known gap.** Live forecasts use the newest weather run for the target day, which is slightly
better than the archived 24/48/72-hour forecasts the model trained on. This makes live inputs
better than training inputs, so it should not hurt; the live record shows whether it matters.

**If data is stale** (newest complete day more than 3 days old) no forecast is issued for that city.

## 3. Model: gradient-boosted quantiles, one per city and lead

**Decision.** scikit-learn `HistGradientBoostingRegressor` with the quantile loss for the 10th, 50th
and 90th percentile, on log(1 + PM2.5), separately for each city and lead (0, 1, 2 days).

**Why.** Trees cope with missing values (monitors go offline), need no scaling, and capture
interactions such as "low wind and no rain". Quantile loss gives a median forecast and an 80%
range from one model family. The log transform handles the skew; quantiles are unchanged by a
monotone transform, so back-transformed quantiles are exact.

**Fallback.** If the live weather forecast cannot be fetched, or a city has too few days with
archived weather, a model without the weather features is used and the ledger records it.

**Rejected.** Deep learning (a few hundred rows per city and lead: nothing to gain, much to
explain), one global model (cities differ in level, season and sources), ARIMA (cannot use weather
cleanly and gives no honest ranges).

**How it could be wrong.** The linear baseline is trained on the same features. If it beats the
boosted model, the dashboard says so.

## 4. Baselines the model must beat

| Baseline | What it says | Why it is there |
| --- | --- | --- |
| Yesterday repeated (persistence) | the next day looks like the last complete one | the guess everyone makes; skill is measured against it |
| Usual for the season (climatology) | the typical value for this time of year | shows whether the model learns more than the calendar |
| Ridge regression | the same features, linearly | shows whether trees add anything |
| CAMS, rescaled | the Copernicus atmosphere model, multiplied by observed/CAMS over the last 28 days (bounded 0.5 to 8) | a physical model that someone else maintains; if it wins, a statistical model is not worth running |

**Skill** is `1 − MAE(model) / MAE(persistence)`, reported with a 95% interval from a block
bootstrap of 7-day blocks (`metrics.py`). An ordinary bootstrap would treat neighbouring days as
independent and claim too much certainty.

## 5. Prediction ranges: quantiles, then conformal calibration

**Decision.** The 10th and 90th percentile models give a raw 80% range. It is then widened or
narrowed by split-conformal calibration for quantile regression (Romano, Patterson and Candès,
2019), in log units: look at how far recent out-of-sample outcomes fell outside their raw range,
take the 80th percentile of those misses, and shift both ends by that amount. At least 30 recent
scored forecasts are needed; otherwise the raw range is published and marked uncalibrated.

**Why.** A model fitted on the past is usually too confident on new data. Calibration repairs this
using only outcomes that were already known that morning (`target_date < issue_date`), from the
backtest and from the live ledger (a live forecast replaces the backtest row for the same day).

**Test of the idea.** The dashboard reports how often the 80% range held, for the replay and for
live forecasts separately.

## 6. Evaluation: replay the past under the same rules

**Decision.** An expanding-window backtest: first test day after 365 days of data, retrain every
30 days, each fold trained only on rows allowed by the embargo. It produces predictions for all
models, the calibrated ranges (using the same rolling rule as production) and the metrics
(MAE, RMSE, bias, skill, range coverage, band accuracy, alert precision and recall at 60 and
90 µg/m³ with 95% intervals). It runs weekly in the daily workflow.

**Reported separately:** the replay of the past and the live forecasts. They answer
different questions: the replay has far more days, the live record cannot have been tuned.

## 7. The ledger: append-only, first write wins

**Decision.** `ledger/forecasts.csv` is keyed by (issue date, city, lead). Running a day twice
keeps the first forecast. `ledger/outcomes.csv` holds the measured daily mean, added two days after
the day ends so late readings can arrive. Scoring is a join of the two. Every forecast row stores
its inputs (feature values, number of training rows, whether weather was used, whether the range was
calibrated).

**Why.** The commit history of a public repository is a timestamp the author cannot quietly
change: it turns "I forecast this" into something a reader can verify.

**Limit.** A commit time is only as trustworthy as the history of the repository. It proves
"saved by then" to a reader who trusts GitHub, which is the claim the project makes.

## 8. Advice text: facts from the forecast, words from a template or a checked model

**Decision.** The numbers in a notice always come from the forecast. Templates exist in English,
Bengali and Hindi. A language model is optional: it is given the structured facts and told to use no
other number, and its text is published only if a checker accepts it (every number comes from the
facts, every expected value appears, the script and the city name are right, no links or markdown).
If any check fails, the template is published and the failure is recorded.

**Why.** A language model that invents a number in a health notice is worse than no model.
Putting the check in code, outside the model, means the guarantee does not depend on the model
behaving.

**Limit.** The Bengali and Hindi templates and any model output in those languages can contain
mistakes; the page says so.

## 9. Operations

- **Schedule.** One GitHub Actions run a day, scheduled for 09:10 IST, after the morning's readings
  are in. Forecasts are refused before 06:00 IST. GitHub starts scheduled runs when it has room, and
  the first one (28 November) started at 17:47 IST, so the time a forecast was really saved is in
  `issued_at` and the dashboard shows that, not the time of the latest run.
- **Failure isolation.** One city or one provider failing is recorded and the rest carries on. A
  refused API key is reported once, not once per city.
- **Health.** Each run writes `reports/status.json` (data freshness, sensors reporting compared with
  a normal month, hourly coverage, archived weather age, forecasts issued, backtest age, live error
  against backtest error, Diwali dates still ahead). A failing check fails the workflow, so GitHub
  e-mails the owner; the dashboard shows the same report and a banner when its forecasts are old.
- **Rate limits.** OpenAQ allows 60 requests a minute and 2,000 an hour; the client stays under
  50 and 1,800 and stops (rather than waiting an hour) when the budget is gone. The first download
  of the history is spread over several runs that start each other.
- **GitHub switches scheduled workflows off after 60 days without repository activity.** The daily
  data commit counts as activity, and the workflow also re-enables itself each run.
- **Dashboard.** One static page with the data inlined, no libraries and no requests to other
  sites, so it works offline and cannot break because a CDN did. All text from the data is inserted
  as text, never as HTML.

## 10. Things deliberately not done

- No spatial model and no satellite data: a city mean is the target, and a better target is a
  different project.
- No hyperparameter search on the live data: settings are fixed in `config.yaml` and changing
  them is a commit, so the history shows when the model changed.
- No automatic Diwali dates: they are in `config.yaml`, and the health check warns when fewer
  than 45 days of them remain.
- No claims before measurements: the README and the dashboard show accuracy numbers only when
  the backtest or the ledger has produced them.

## 11. What the real services taught me

The first contact with OpenAQ and Open-Meteo happened on 28 November 2026, through the
`Probe the real services` workflow, which saves every answer as it came. Several things differed
from what the documentation suggests, and each changed the code:

- **A location is dated by its newest sensor.** OpenAQ lists a monitoring station as a *location*
  with a first and last reading, but a location holds many sensors (CO, NO2, PM10, PM2.5, ...), and
  its dates are those of the sensor that reported last. The first probe asked for hourly values of
  a "currently reporting" station and got an empty answer, because the PM2.5 sensor itself had
  stopped years earlier. The probe now asks every PM2.5 sensor for its own first and last reading
  (the *census* table in its summary), and the pipeline's station lookup does the same
  (`OpenAQ.discover(city, active_since=...)`).
- **Old and new sensors sit side by side.** Most CPCB stations have an old PM2.5 sensor that stops
  in 2022 (mostly on 31 October) and a new one that starts on 19 February 2025; nothing is
  published in between. Of the PM2.5 sensors listed around each city, 10 of 24 (Kolkata), 49 of
  120 (Delhi) and 10 of 21 (Bengaluru) are alive. Without the sensor-level dates, the first
  history download would have spent most of its requests asking dead sensors for years of nothing.
- **So the city series starts on 19 February 2025.** Before that date a city has at most one
  reporting monitor (a US consulate monitor in Kolkata, the US embassy monitor in Delhi), which is
  fewer than the minimum number of stations an hour needs (`min_stations`). The usable history is
  therefore about 21 months, and a backtest that trains on its first 365 days tests on the rest. A
  forecast season it cannot cover is said so in the README's limitations.
- **Hourly values are the provider's own hourly means.** Each hourly row says how many of the
  expected readings it is built from (`coverage`); some hours rest on 2 of 4 readings. They are
  kept as they are; weighting hours by their coverage is a possible refinement that would have to
  show a gain in the backtest.
- **Open-Meteo's archive of past forecasts is slow the first time a window is asked, and instant
  after that.** The first history download used 120-day windows, timed out at 30 s on all three
  cities and left no weather at all. A probe then measured the same 120-day window at 115 s, and
  at 1.5 s half an hour later. A second probe asked 30-day windows at a place nobody had asked
  about before: 7.6 s (October 2026), 20.5 s (March 2026), 4.8 s (September 2025), 2.3 s (March
  2025), 0.14 s (September 2024) and 4.3 s (March 2024), and 0.13 s for the March 2024 window
  asked a second time. So the delay does not follow the age of the days, nor clearly their number;
  it is the first read. The weather is now fetched in 30-day windows, each saved as soon as it
  arrives, so a failure half-way keeps what was done and the next run carries on. In the second
  history download 6 of the 108 windows ran past the 60 s limit at least once (two of them three
  or four times in a row) and the whole download took about 40 minutes. A daily run asks
  for a few recent days, so this only matters for the very first download. That download now stops
  by itself after 100 minutes (`ingest --max-minutes`), keeps what it has, and logs one line per
  sensor and per weather window with the time it took.
- **Weather is only downloaded for days that have a PM2.5 value.** The training table is built on
  the days that have a city PM2.5 value (`features.build_table` reindexes the weather onto them),
  so weather from before 19 February 2025 is never used. `weather.history_start` is 2025-01-01,
  which leaves a few weeks of margin; the second download had fetched 14 months more than this.
- **Open-Meteo's archive of past forecasts begins in February 2024.** January 2024 comes back
  empty (not as an error), so the history starts there. The weather and CAMS answers otherwise
  matched the documentation (21 weather columns, 0 % missing).

The checks behind each statement are the probe's summary and its saved raw answers; the code that
copes with them is tested with answers in the same shape (`tests/helpers.py`).

## 12. What the first replay showed

The first replay on real data ran on 28 November 2026 and covers 21 February to 27 November 2026,
retrained every 30 days; the numbers are in the README and on the dashboard. The code that builds
features, fits models, calibrates ranges, scores them and cleans readings, and the `model`,
`backtest` and `alerts` settings, are exactly as committed on 27 November 2026, before any real
data was downloaded (`git log` shows no later commit for those files; `config.yaml` has changed
since only in two download settings, `weather.chunk_days` and `weather.history_start`). This is
what came out, most important first:

- **The weather forecast helps in every city and for every forecast day.** Taking it away raised
  the typical miss in all 9 combinations, by 0.5 to 3.1 µg/m³, and each 95% interval stayed above
  zero. Without it, the boosted model's gain over yesterday's value for tomorrow and the day after
  was between −12% and +2%, and every one of those intervals included zero. This is the clearest
  finding. It is measured with archived forecasts, the predictions that existed at the time, which
  is all a live forecast has; using the weather that actually happened would test something the
  live system can never have.
- **The boosted model's typical miss was smaller than yesterday's value repeated in all 9
  combinations, but the 95% interval was entirely above zero in only 3** (Delhi for the same day,
  Kolkata for tomorrow and for the day after). In the other 6 the interval includes zero (for
  Delhi's day after only just: −0.4% to +28%). About nine months of test days cannot tell the
  model from the simple guess there.
- **The linear model had the smaller typical miss in 6 of 9** (all three days in Bengaluru, Delhi
  for tomorrow and the day after, Kolkata for the day after). The boosted model had it in the
  other 3: Delhi and Kolkata for the same day, and Kolkata for tomorrow, where the two differ by
  0.001 µg/m³. The summary has no interval for the difference between these two models, so none
  of these gaps is called clear. Section 3 said that if the linear model beat the boosted one the
  dashboard would say so, and it does. Nothing was changed because of this. Choosing a model from
  the test result would make the test less honest, and winter, which the replay does not contain,
  is where a non-linear model has most to gain. That is a hypothesis, not a finding. Once winter
  days are in the replay, a decision to keep, replace or combine the models will be a commit whose
  message carries this result.
- **The 80% ranges were a little too narrow.** After calibration they held on 74% to 79% of the
  days; the raw quantile ranges held on 48% to 60%, so the calibration did most of the work but not
  all of it. It looks back 180 days of scored forecasts. Other window lengths have not been tried.
- **The replay has no winter.** The city series start on 19 February 2025 (section 11) and the
  first 365 days are for training only, so the first test day is 21 February 2026: December 2025
  and January 2026 are in the training data, and none of their days is tested. The README and the
  dashboard say so in the same sentence (`reports.replay_season_note`). The live record will be the
  first test on winter days.
- **About 7% of the days have no usable value** (46 to 48 of the 647 days from 19 February 2025 to
  27 November 2026), and 46 of them are the same days in all three cities (for example 11 to 20
  January 2026), so the gaps come from the data feed, not from single monitors.

The first live forecasts were saved on the afternoon of 28 November 2026 (13:50 IST, `issued_at` in
`ledger/forecasts.csv`) by a run started by hand, not at 09:10 IST by the schedule. Every PM2.5
input of a forecast comes from days before the issue day (`features.pm_features`), so the later
hour gave the model none of that day's readings. The weather forecast is the latest one available
when the run starts, so for this run it was an afternoon forecast, which is the difference the
README lists under weather freshness. The first scheduled run, which GitHub started at 17:47 IST
the same day, found all nine forecasts already saved and added none, as designed. From then on the
schedule issues the forecasts, at whatever time GitHub starts the run.
