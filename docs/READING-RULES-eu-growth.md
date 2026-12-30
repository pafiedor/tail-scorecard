# Reading rules of the second application (`eu-growth`)

These rules fix the words the README may use about a model against a benchmark in the second application,
growth at risk and the credit perimeter. They were fixed on 30 December 2026, before any backtest of this
application on real data, and this file is not edited afterwards. The first application has its own rules in
a separate file; nothing here applies to it or changes it.

## What is labelled

Six comparisons, at the 0.10 quantile only. At each of the two horizons, 4 quarters and 12 quarters:

1. `bank_credit` against `stress`
2. `total_credit` against `stress`
3. `total_credit` against `bank_credit`

The first name is the model, the second the benchmark. Everything else is reported as numbers without a
label: the other quantiles, every other comparison, skill by country, and scores for the panel that includes
Ireland and Luxembourg.

## What is forecast, and by which models

For each country, the forecast is of the average annualised growth of real GDP over the next h quarters.
GDP is seasonally adjusted. h is 4 and 12.

The h quarters are counted from the base quarter, not from the origin. The base quarter of a country at an
origin is the last quarter of its GDP known at the origin; it can differ between countries at one origin. The
outcome quarter is h quarters after the base quarter. The forecast, and the outcome it is scored against, is
400/h times the log change of real GDP from the base quarter to the outcome quarter. The outcome is measured
in the latest vintage of GDP in the data fetched for the backtest.

A series is known at an origin in one of two ways. At an origin on or after the date of the earliest vintage
in the archive of the series, it is read as it stood on the origin: the values current on that day, without
the observations first published later. At an origin before that date, the latest, revised values are used,
cut off by the publication lag of the series: only the observations of periods that begin no later than the
month of the origin less that lag, which is a number of months set for each series in the registry of the
application. This second way is not real time: revisions made after the origin are in the values. The stress
index has no archive and is always read the second way. GDP and the two credit ratios are read the first way
wherever their archives reach. Each forecast records which way its GDP and its two credit ratios were read.

The three models named above are pooled quantile regressions with country fixed effects, fitted on the same
rows: at each origin, the training rows on which every predictor of every model is present.

Each model is estimated at the quantiles 0.10, 0.25 and 0.50. Where a country's three forecasts at an origin
cross, they are sorted, so that the forecast scored at 0.10 is the lowest of the three. A model that lacks
one of the three for a country at an origin has no forecast for it there.

- `stress`: the country's own growth over the last 4 quarters and over the last quarter, and its financial
  stress index, averaged over the quarter. The index is the country-level index of financial stress of the
  European Central Bank (CLIFS), which is monthly.
- `bank_credit`: the `stress` model plus the 8-quarter change in bank credit to the private non-financial
  sector, % of GDP, in points.
- `total_credit`: the `stress` model plus the same change for credit from all lenders.

Both credit ratios are from the credit statistics of the Bank for International Settlements (BIS): credit to
the private non-financial sector, % of GDP, quarterly, from domestic banks for `bank_credit` and from all
sectors for `total_credit`.

## Sample

- **Countries.** The member states of the European Union and the United Kingdom for which all four inputs
  exist: real GDP, bank credit, total credit and the financial stress index. Which countries have them is
  settled by the check of the series, before the backtest. Ireland and Luxembourg are left out by rule: their
  GDP and their credit ratios are dominated by multinational and financial-centre activity.
- **Training rows.** A training row of a country at an origin, for a horizon of h quarters, is a quarter for
  which, in the data known at the origin, every predictor of every model is present, and so is the growth of
  GDP over the h quarters that follow it.
- **Origins.** Origins are quarter ends. For each horizon, the first origin is the first quarter end at which
  at least 10 countries each have 60 training rows. From then on every later quarter end is an origin of that
  horizon, up to the last one the data cover. The two horizons do not start at the same origin.
- **Countries forecast at an origin.** A country is forecast at an origin only when it has 60 training rows
  there and every predictor of every model is known for its base quarter. This holds for every model alike,
  whichever predictors the model uses. The stress index and the two credit changes are carried forward at most
  2 quarters, in the training rows as for the base quarter; growth is not carried. A country with fewer than
  60 training rows at an origin is not in the rows the models are fitted on either; a country with 60 that
  lacks a predictor for its base quarter stays in them.

## Scoring

- **Loss.** The pinball loss at the quantile, per country and origin. Origins are quarter ends. At each
  origin the loss of the model and the loss of the benchmark are averaged across the countries for which both
  have a forecast and the outcome is known. A comparison is scored on that one series of pairs per origin:
  countries are not counted as separate observations.
- **Origins counted.** The origins of a comparison in a sample are those with at least one country for which
  both have a forecast and the outcome is known. An origin whose outcome is not known yet for any country is
  not one of them, though forecasts were made at it: such are the last h origins or so of the data. Only
  these are counted: in the skill, the test, the number of windows, the limit of 30 origins and the
  simulation. Wherever this file gives a number of origins below, it is this number.
- **Skill.** One minus the ratio of the model's mean loss over the origins to the benchmark's.
- **Test.** The Diebold-Mariano test on the series of the model's loss less the benchmark's: Newey-West
  variance with Bartlett weights and lag h - 1 for a horizon of h quarters, the Harvey-Leybourne-Newbold
  small-sample correction, and Student's t with one degree of freedom fewer than there are origins. A negative
  statistic favours the model. The p-value is one-sided, and a small one favours the model. With fewer than 30
  origins there is no p-value.
- **Windows.** The window of a forecast is the quarters after its base quarter up to and including its outcome
  quarter: h quarters, counted from the base quarter and not from the origin. At 4 quarters, a forecast made
  at the origin 31 March 2019 for a country whose GDP is then known to 2018Q4 has the window 2019Q1 to 2019Q4.
  The number of windows reported is the number of origins divided by h, rounded down: the windows
  that do not overlap, not origins times countries.
- **Samples.** Three:
  - `full`: every forecast;
  - `ex_2020_21`: without the forecasts whose window touches 2020Q1 to 2021Q4, both quarters included;
  - `ex_2008_13`: without the forecasts whose window touches 2008Q1 to 2013Q4, both quarters included.

  A forecast is left out on its own window, country by country, before the average across countries is taken.
  At one origin some countries can be left out and others kept: the origin then stays in the sample, with the
  average over the countries kept. An origin at which no country is kept is not in the sample.

## The size of the test is measured before the test is used

The test above is known to reject too often when windows overlap. So, for each of the six comparisons, it is
first simulated with no true difference between the two forecasters, at the dimensions of that comparison in
the full sample:

- the number of origins, counted as above;
- the horizon h;
- the number of countries: the median, across those origins, of the number of countries in the average,
  rounded down.

The simulation is `tail_scorecard.eu_growth.scoring.simulate_size`, as committed with this file. It has
`SIZE_REPS` = 2000 repetitions and uses numpy's default generator, started from `SIZE_SEED` = 20261230 for
each comparison. Each repetition draws, in this order, all standard normal:

1. a common shock for each of (origins + h - 1) quarters;
2. a country shock for each of those quarters and each country, quarter by quarter;
3. one value per origin for the first forecaster's error;
4. one value per origin for the second forecaster's error.

A country's shock in a quarter is the common shock plus its country shock. Its outcome at an origin is the sum
of its shocks over the h quarters that follow, so the windows of neighbouring origins overlap, and the outcome
has a standard deviation of the square root of 2h. Each forecaster reports the true 0.10 quantile of the
outcome (that standard deviation times the 0.10 quantile of the standard normal distribution) plus its own
error, the same for every country. The error is a first-order autoregression across origins with coefficient
0.9 and a stationary standard deviation of 0.3 times the outcome's, started from its stationary distribution.
The two errors are independent, so neither forecaster is better. The first plays the model, the second the
benchmark, and the comparison is scored at the 0.10 quantile and tested exactly as above.

Two numbers come out:

- the **rejection rate**: the share of the 2000 repetitions with a p-value below 0.10;
- the **critical value**: the 10th percentile of the 2000 statistics (numpy's default, linear interpolation).

`SIZE_LIMIT` = 0.12. The test **passes** when:

- the rejection rate is at most 0.12 and the p-value is below 0.10; or
- the rejection rate is above 0.12 and the statistic is below the critical value.

It does not pass when the statistic, the p-value, the rejection rate or the critical value is missing.

With fewer than 30 origins in the full sample the test has no p-value, so there is no rejection rate to
measure. Nothing is simulated for that comparison: its rejection rate and its critical value are missing, the
test does not pass, and `test_size.csv` gives its rule as `no test`. The same holds for a comparison with no
country in the average. Otherwise the rule is given as `p < 0.10` or as `statistic < critical_value`.

The rejection rates and critical values are not written in this file: they depend on the number of origins and
of countries in the backtest, which are not known before it is run. They are fixed by the procedure above, and
the command `score` writes them to `test_size.csv`, one row per labelled comparison, with the dimensions used
and the rule that applied.

## The words

For a labelled comparison, the full-sample condition is: skill above zero in `full`, and the test passes in
`full`.

- "beats": the full-sample condition holds, and skill is above zero in both `ex_2020_21` and `ex_2008_13`.
- "beats only with 2008-13": the full-sample condition holds, skill is above zero in `ex_2020_21` and is not
  above zero in `ex_2008_13`.
- "beats only with 2020-21": the full-sample condition holds, skill is above zero in `ex_2008_13` and is not
  above zero in `ex_2020_21`.
- "beats only with both episodes": the full-sample condition holds, and skill is above zero in neither
  `ex_2020_21` nor `ex_2008_13`.
- "does not beat": anything else.

A skill that is missing is not above zero.

`tail_scorecard.eu_growth.verdict.verdict` and `scoring.passes` implement them.
