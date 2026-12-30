# Deviations

## 2026-12-19: pyarrow added to the dependencies

The fixed dependency list has no parquet engine, and the cache is written as parquet
(`<cache_dir>/<key>.parquet`). `pyarrow` is added to the dependencies in `pyproject.toml` so that pandas can
write and read those files. Nothing else about the cache changes.

## 2026-12-19: FRED endpoints checked against the documentation

The endpoints and parameters in `tail_scorecard.sources` were checked on 2026-12-19 against the FRED API
documentation (`fred/series`, `fred/series/observations`, the real-time period page and the error page) and
match the plan: no difference in endpoint, in `realtime_start=1776-07-04`, `realtime_end=9999-12-31`,
`file_type=json`, or in paging by `limit` (at most 100000, the value used) and `offset`.

Two points the documentation adds, neither a change of method:

- The observations page gives limits on the number of vintage dates in one request (2000 for JSON), stated
  for the `vintage_dates` parameter. It does not say whether a request over the full real-time range of a
  series with more vintage dates than that is refused. The code does not split the real-time range. If FRED
  refuses such a request, `fetch_all` reports FRED's message for that series and leaves its cache file as it
  was; splitting the range would then be a further change, to be recorded here.
- Errors come back as JSON with `error_code` and `error_message`; the documented statuses are 400, 404, 423,
  429 and 500, with 429 served above 120 requests a minute. The code retries 429, any 5xx status and a failed
  connection, up to 5 attempts with waits of 2, 4, 8 and 16 seconds; any other status fails at once.

## 2026-12-19: construction earnings series is AHECONS

The registry's candidate FRED code for `ahe_construction`, `CEU2000000008`, does not exist: the live series
check (`tail-scorecard check-series`, run on 2026-12-19) got HTTP 400 from FRED with "The series does not
exist". A FRED API series search for the described series returned exactly one monthly, not seasonally
adjusted series with the matching title: `AHECONS`, "Average Hourly Earnings of Production and Nonsupervisory
Employees, Construction", with observations from 1947-01-01. The registry code of `ahe_construction` is
changed from `CEU2000000008` to `AHECONS`; nothing else in its row changes. The same search found the
seasonally adjusted sibling, `CES2000000008`, which was not chosen because the design asks for not seasonally
adjusted series. The other seven FRED codes passed the check.

## 2026-12-19: quantile regression at the iteration limit gives a forecast

The models turned statsmodels' `IterationLimitWarning` from a quantile regression into "cannot forecast". In
the first backtest run on the real data this left about 3% of the forecasts of `own_history` missing, 6 to 11%
of those of `signals`, and about 10% of those of `signals_supply` after its first possible forecast. The
solver (iteratively reweighted least squares, at most 1000 iterations) often moves between near-optimal
solutions without meeting its tolerance, and origins lost this way are not lost at random.

What was measured, on the training panels only: for a sample of 217 fits that reached the iteration limit (up
to 6 origins drawn at random, with a fixed seed, for each of the 6 targets, 2 horizons and 3 models; 61, 86
and 70 fits at the quantiles 0.5, 0.9 and 0.95; 69, 74 and 74 for `own_history`, `signals` and
`signals_supply`), the in-sample check loss of the estimate statsmodels returns was compared with the exact
minimum from a linear programme (scipy's HiGHS, in a scratch script outside the package). All 217 (100%) were
within 0.1% of the minimum; the median excess was 0.00002% and the largest 0.003%. The forecast at the origin
differed from the linear programme's by a median of 0.002 percentage points (0.002 of the standard deviation
of that model's forecasts across origins), by 0.09 points at the 95th percentile, and by at most 0.37 points
(0.13 standard deviations) in all but one fit. The exception, `ppi_resi_inputs_goods` at 12 months,
`signals_supply`, quantile 0.9, origin 2009-03-31, 122 training rows, differed by 3.0 points (0.63 standard
deviations) with a check loss 0.0008% above the minimum: there the loss is nearly flat and the data do not
pin the forecast down, whichever solver is used.

The rule was set before the measurement: if at least 99% of the sampled fits were within 0.1% of the minimum,
treat the iteration limit as a usable fit, as statsmodels does (it warns and returns the estimate); otherwise
refit once with `max_iter=10000` and give no forecast if that also reaches the limit. The first branch
applies. A quantile regression at the iteration limit now forecasts from the returned estimate. It still
gives no forecast when the fit raises, the design is rank deficient, or a forecast is not finite. GARCH is
unchanged.

This was decided before any score was read, on in-sample fit quality only: no pinball loss, skill score or
comparison of forecasts with outcomes was computed or looked at, and the forecasts must be regenerated before
scoring.

## 2026-12-19: `signals_supply` has no forecast before 2008

`results/scorecard.csv` counts 22 to 545 missing forecasts for `signals_supply` at the 3-month horizon and 31
to 554 at the 12-month horizon, depending on the target: far more than 5% of its forecasts. This is not a fit
that fails. The supply-chain index starts in 1998-01, and a quantile regression needs 120 complete training
rows, each with the index and with an outcome already published at the origin. The first origin with 120 such
rows is 2008-04-30 at the 3-month horizon and 2009-01-31 at the 12-month horizon, for every target. At every
earlier origin `signals_supply` has no forecast, and the backtest keeps those rows as missing, as the design
asks. The count is largest for the targets whose origins start earliest and smallest for
`ppi_resi_inputs_goods`, whose first origin is in 2006.

From its first forecast on, `signals_supply` has no missing forecast for four targets. For `cpi_medical` and
`cpi_vehicle_repair` it has 2 of 224 at the 3-month horizon and 2 of 215 at the 12-month horizon, under 1%:
the origins 2026-02-28 and 2026-11-30, at which `own_history` and `signals` have no forecast for those two
targets either. No other model has a missing forecast anywhere else.

Nothing was changed. The consequences are that `signals_supply` is scored on 203 or 204 origins at the
12-month horizon (16 or 17 windows that do not overlap), all of them from 2009 on, and that its skill against
a benchmark is measured on those origins only.

## 2026-12-19: the Diebold-Mariano test rejects too often at 12 months

Not a departure: a known property of the fixed method, recorded so that the p-values are read correctly. The
design fixes the test of a loss difference as Diebold-Mariano with a Newey-West variance (Bartlett weights,
lag of the horizon minus one), the Harvey-Leybourne-Newbold correction and Student's t. With 12-month windows
that overlap, this variance estimate is too small in samples of this size. In the package's own simulation
under the null of equal accuracy (`test_dm_has_close_to_nominal_size` in `tests/test_scoring.py`: 400 runs of
300 origins at the 12-month horizon), 14% of the p-values are below 0.10 where 10% would be correct; with
four other seeds the share was between 12% and 18%. The test accepts any share between 4% and 18%.

The method was not changed, and neither was the wording threshold of p < 0.10: both were fixed before the
backtest on real data. A p-value just under 0.10 at the 12-month horizon is therefore weaker evidence than it
looks, and the README says so.

## 2026-12-21: the same-rows check, added after the scorecard was read

Not part of the design. The scorecard was published and read on 2026-12-19; this check was added two days
later, because the published skill of `signals_supply` against `own_history` compares a model fitted only on
the training rows where the supply-chain index exists (from 1998) with a benchmark fitted on the target's
full history. That skill mixes what the index adds with what a shorter estimation window does.

`tail_scorecard.us_costs.same_rows` refits three benchmarks at every origin on the training rows where the index is
not missing (`own_history`, `signals` and `unconditional`, the backtest's own model functions, with the same
minimum of 120 rows) and scores `signals_supply`, recomputed exactly as in the backtest, against each on the
origins where both have a forecast and an outcome: skill, the Diebold-Mariano p-value, and skill without
2021-22, for both horizons and all six targets. `tail-scorecard same-rows` writes
`results/same_rows_check.csv`, 108 rows of numbers. The reading rules are not applied to that file: it has no
label column and the code does not call `tail_scorecard.verdict`.

It changes no label, no existing column of `results/scorecard.csv`, and nothing in `docs/READING-RULES.md`.
The result block of the README gained a second mark (‡) on the three `signals_supply` rows labelled "beats"
and a footnote, and its count sentence moved above the table; the words and numbers of the block are the same.
`results/series_checked.csv` gained a row for the supply-chain index and three columns at the end
(`source_url`, `fetch_date`, `observation_end`), blank for the FRED series.

Outcome, 12 months ahead against `own_history` on the same rows, 203 origins (16 windows) each: for
`cpi_medical` the skill is -0.02 (p = 0.551) at the 0.9 quantile and +0.08 (p = 0.369) at 0.95, where the
published figures are +0.24 and +0.27; the two "beats" do not survive the check. For `cpi_vehicle_repair` at
0.95 it is +0.50 (p = 0.056; +0.50 without 2021-22), where the published figure is +0.38; that one does. The
labels stay as published.

## 2026-12-21: real-time coverage is thin

Not a departure: a property of the data, recorded here because the design is called real-time. A series is
read from its vintages only at origins on or after its first vintage date in FRED's archive; before that the
latest, revised values are used, cut off by the publication lag. First vintage dates in the cache fetched on
2026-12-19: `WPUSI012011` and `WPUIP2311001` 2015-03-13, `AHECONS` 2014-03-07, `CPIMEDNS` 2009-02-26,
`CUUR0000SETD` 2011-04-15, `CEU0500000008` 2011-03-04, `UNRATE` 1960-03-15, `WTISPLC` 2016-10-13. The
supply-chain index has no vintages.

The share of scored 12-month forecasts for which the target and every predictor were read from vintages
(`share_vintage`, full sample), by target in the order of the registry: 18%, 55%, 20%, 27%, 32% and 35% for
`unconditional`, `own_history` and `garch`; 16%, 47%, 16%, 15%, 20% and 22% for `signals`; 0% for
`signals_supply` on every target. Only for `ppi_resi_inputs_goods`, and there not for `signals`, is it more
than half. Every `signals_supply` forecast is pseudo-real-time.

## 2026-12-21: the October 2025 value of the consumer-price targets is missing

In the latest vintage of `CPIMEDNS` and of `CUUR0000SETD` the observation for 2025-10 is present and empty
(published on 2025-12-18 together with November); September and November 2025 have values. Nothing is filled
in, as the design asks. For `cpi_medical` and `cpi_vehicle_repair` this means:

- no outcome for the 12-month forecast made at the origin 2024-11-30 or for the 3-month forecast made at
  2025-08-31, which are therefore not scored;
- no forecast from `own_history`, `signals` or `signals_supply` at the origins 2026-02-28 and 2026-11-30,
  where the 3-month or the 12-month change at the last known month needs the missing value (the two missing
  forecasts recorded in the entry on `signals_supply` above);
- `signals_supply` is scored on 203 origins at the 12-month horizon for these two targets and on 204 for the
  other four. Of its 215 origins from 2009-01-31 on, 11 have an outcome month after the end of the data for
  the other targets; for these two, 2 have no forecast, 9 more have an outcome month after the end of the
  data, and 1 has the missing outcome.

The October 2025 value of `UNRATE` is empty as well. No forecast of another target is missing because of it.

## 2026-12-21: `UNRATE` is seasonally adjusted

The design prefers series that are not seasonally adjusted where both exist. The unemployment predictor,
`UNRATE`, is seasonally adjusted (`results/series_checked.csv`); the other seven FRED series are not. `UNRATE`
was the registry's code from the start; the registry has no field for seasonal adjustment, so the series
check did not flag it and it was not recorded earlier. Seasonally adjusted data are revised each year with
new seasonal factors. The vintages of `UNRATE` begin on 1960-03-15, before the first origin of any target
(1963-01-31), and each series is read from its own vintages wherever it has them, so every forecast uses the
unemployment rate as it stood at the origin. Nothing was changed.

## 2026-12-21: a window is forecast and scored again when the archive shows no new month

Not a departure: a property of the backtest as built. The origins are month ends. When the target as known at
one month end has the same last month as at the month end before, the same window, from the same base month
to the same outcome month, is forecast and scored a second time. In `data/forecasts.parquet` this is the case
for 13 pairs of target and origin: `ppi_construction_materials` at 2015-05-31, 2015-06-30, 2015-07-31,
2025-10-31 and 2025-12-31; `ppi_resi_inputs_goods` at 2015-05-31, 2015-06-30, 2025-10-31 and 2025-12-31;
`ahe_construction` and `ahe_private` at 2025-10-31; `cpi_medical` and `cpi_vehicle_repair` at 2025-11-30.
That is 390 of 105,660 rows (13 pairs, 2 horizons, 3 quantiles, 5 models), all scored.

One label is sensitive to it: `garch` against `own_history` for `ppi_resi_inputs_goods`, 12 months ahead, 0.9
quantile. As built: 235 origins, skill +0.32, p = 0.103, skill without 2021-22 -0.17, "does not beat".
Scoring each window once, computed in a scratch script with the functions of `tail_scorecard.scoring` after
keeping the first origin of each target, horizon, quantile, model and base month (keeping the last gives the
same numbers): 231 origins, skill +0.33, p = 0.099, skill without 2021-22 -0.15, which under the reading
rules would be "beats only in 2021-22". The scorecard and the published label, "does not beat", are left as
built.

## 2026-12-21: five of 36 p-values below 0.10, and a weak benchmark on the producer-price targets

Two properties of the published result, recorded so that it is read correctly. Nothing was changed.

Of the 36 full-sample p-values against `own_history` at the 12-month horizon (0.9 and 0.95 quantiles;
`signals`, `signals_supply`, `garch`), 5 are below 0.10. With no model better than the benchmark, 3.6 would
be expected at the nominal 10% and 4.3 to 6.5 at the 12 to 18% measured for this test in the entry above. The
comparisons are not independent.

`own_history` scores below `unconditional` at the 12-month horizon on both producer-price targets
(`skill_vs_unconditional`, full sample): -0.04 at the 0.9 quantile and -0.13 at 0.95 for
`ppi_construction_materials`; -0.09, -0.12 and -0.05 at 0.5, 0.9 and 0.95 for `ppi_resi_inputs_goods`, and
-0.04 at 0.5 at the 3-month horizon. It is above zero for `ppi_construction_materials` at 0.5 at 12 months
(+0.03) and at all three quantiles at 3 months, for `ppi_resi_inputs_goods` at 0.9 and 0.95 at 3 months, and
everywhere on the other four targets. On the producer-price targets, skill against `own_history` at 12 months
is therefore measured against a benchmark that is itself worse than the quantiles of past changes.

## 2026-12-30: the FRED search and the ECB data service checked against the documentation

Two endpoints are added to `tail_scorecard.sources` for the second application. No request was made to either
when they were written.

FRED `fred/series/search`, checked on 2026-12-30 against its page in the FRED API documentation: the endpoint
is `https://api.stlouisfed.org/fred/series/search`; `search_text` holds the words; `limit` is between 1 and
1000 (1000 by default; `fred_search` asks for 20 unless told otherwise); `file_type=json`; the default
`search_type` is `full_text`, ordered by `search_rank`, descending. The series are listed under `seriess`,
each with the eight fields `fred_search` returns. The `fred/series` page shows `units` and `observation_end`
in the entry of a series, which `fred_metadata` returns whole.

ECB Data Portal: the documentation pages (`data.ecb.europa.eu/help/api/`) answered HTTP 503 to every attempt
on 2026-12-30, so they were read only through the extracts a web search gives of them. According to those:

- A data query is `https://data-api.ecb.europa.eu/service/data/<dataflow>/<key>`, as in the documentation's
  example `https://data-api.ecb.europa.eu/service/data/EXR/M.USD.EUR.SP00.A?format=csvdata`. This is the form
  in the plan: the dataflow is the part of the full series key before the first point.
- CSV is asked for with the parameter `format=csvdata` or with the header `Accept: text/csv`. The code uses
  the parameter, so requests to the ECB carry the same headers as all others.

Not confirmed from the ECB's own pages: the column names `TIME_PERIOD` and `OBS_VALUE`, and quarters written
as `2020-Q1`. Both come from third-party descriptions of the service. `ecb_series` accepts only months
(`2020-01`) and quarters in that form, and reports an error for a response without those columns, with any
other period, or with two values for one period; the first fetch will show whether they are right.

## 2026-12-30: the test threshold of the second application is fixed by its recipe, not as a number

The design of the second application asks that the simulation of the test's size, its seed and the resulting
threshold be committed with the wording rules. `docs/READING-RULES-eu-growth.md` commits the simulation and
its seed, and not the threshold as a number. The simulation is run at the dimensions of each labelled
comparison (the number of origins in the full sample, the horizon, and the median number of countries at an
origin, rounded down), and the first and the last are not known until the backtest has run on real data, which
the rules must precede.

What is fixed in the rules file instead is everything that determines the numbers: the data generation and the
order of its draws, `SIZE_REPS` = 2000, `SIZE_SEED` = 20261230, which dimensions are plugged in, how the
rejection rate and the 10% critical value are computed, `SIZE_LIMIT` = 0.12, and the rule each outcome selects.
The code is `tail_scorecard.eu_growth.scoring.simulate_size`, committed with the rules file; it gives the same
result for the same arguments. The command `score` writes the rejection rate, the critical value and the rule
that applied to `test_size.csv`, one row per labelled comparison.

Nothing in the procedure can be chosen after the scores are read: the only inputs that come from the backtest
are counts of origins and of countries.

## 2026-12-30: the first origin of the second application is set for each horizon

The design of the second application speaks of one first origin: the first quarter end at which at least 10
countries each have 60 training rows. `docs/READING-RULES-eu-growth.md` and the code
(`tail_scorecard.eu_growth.backtest.run_backtest`) apply that condition to each horizon on its own. A training
row needs the growth of GDP over the h quarters that follow it, so the 12-quarter horizon reaches 60 rows 8
quarters after the 4-quarter one, and the two horizons do not start at the same origin.

Two more things follow from the rules file and are not in the design:

- The minimum of 10 countries sets the first origin only. From then on every later quarter end is an origin of
  that horizon, with however many countries have 60 training rows there, even fewer than 10.
- An origin is counted in a comparison only when the outcome is known for at least one country for which both
  the model and the benchmark have a forecast. Forecasts are made at the last origins of the data, whose
  outcomes are not known yet; those origins are in no skill, test, number of windows or simulation.

Both were fixed in the rules file before any backtest of the application on real data.

The command `score` relies on the per-horizon start: it writes nothing and fails when a horizon never started,
since the scorecard would then carry fewer than the six labels the rules promise.
