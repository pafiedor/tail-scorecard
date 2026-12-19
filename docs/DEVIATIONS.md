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
