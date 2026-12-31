# tail-scorecard

When a model forecasts the upper tail of a monthly cost index 12 months ahead, using only what was known at
the time, does it do better than a quantile regression on the index's own recent changes? This repository
asks that of three models and six US cost indices that drive insurance claims costs, and words the answer by
rules fixed before the backtest was run. A second application, on credit measures and the lower tail of GDP
growth in European countries, is set out
[further down](#second-application-growth-at-risk-and-the-credit-perimeter).

Outside signals do not beat a target's own history for these six indices. The one exception that survives a
like-for-like check is the supply-chain index for vehicle repair costs, on 16 windows and pseudo-real-time
data.

<!-- result:start -->
Of the 36 comparisons with `own_history` at the 12-month horizon: 4 "beats", 1 "beats only in 2021-22" and 31 "does not beat".

| Target | Quantile | Model | Against `own_history` | Skill | p-value | Skill without 2021-22 | Windows | Exceedances |
|---|---|---|---|---|---|---|---|---|
| `ppi_construction_materials` | 0.9 | `signals` | does not beat | -0.06 | 0.891 | -0.08 | 59 | 110 |
| `ppi_construction_materials` | 0.9 | `signals_supply` † | does not beat | -0.39 | 0.994 | -0.68 | 17 | 22 |
| `ppi_construction_materials` | 0.9 | `garch` | does not beat | +0.00 | 0.469 | -0.00 | 59 | 153 |
| `ppi_construction_materials` | 0.95 | `signals` | does not beat | -0.08 | 0.921 | -0.11 | 59 | 73 |
| `ppi_construction_materials` | 0.95 | `signals_supply` † | does not beat | -0.30 | 0.987 | -0.38 | 17 | 13 |
| `ppi_construction_materials` | 0.95 | `garch` | does not beat | +0.04 | 0.308 | +0.03 | 59 | 103 |
| `ppi_resi_inputs_goods` | 0.9 | `signals` | does not beat | -0.03 | 0.874 | -0.08 | 19 | 49 |
| `ppi_resi_inputs_goods` | 0.9 | `signals_supply` † | does not beat | +0.16 | 0.199 | -0.16 | 17 | 29 |
| `ppi_resi_inputs_goods` | 0.9 | `garch` | does not beat | +0.32 | 0.103 | -0.17 | 19 | 47 |
| `ppi_resi_inputs_goods` | 0.95 | `signals` | does not beat | -0.05 | 0.892 | -0.03 | 19 | 37 |
| `ppi_resi_inputs_goods` | 0.95 | `signals_supply` † | does not beat | +0.19 | 0.149 | -0.24 | 17 | 22 |
| `ppi_resi_inputs_goods` | 0.95 | `garch` | beats only in 2021-22 | +0.49 | 0.096 | -0.24 | 19 | 31 |
| `ahe_construction` | 0.9 | `signals` | does not beat | -0.14 | 0.888 | -0.08 | 59 | 76 |
| `ahe_construction` | 0.9 | `signals_supply` † | does not beat | -0.54 | 0.826 | -0.09 | 17 | 39 |
| `ahe_construction` | 0.9 | `garch` | does not beat | -0.24 | 0.998 | -0.27 | 59 | 7 |
| `ahe_construction` | 0.95 | `signals` | does not beat | -0.32 | 0.971 | -0.24 | 59 | 49 |
| `ahe_construction` | 0.95 | `signals_supply` † | does not beat | -1.08 | 0.881 | -0.28 | 17 | 27 |
| `ahe_construction` | 0.95 | `garch` | does not beat | -0.23 | 1.000 | -0.24 | 59 | 1 |
| `cpi_medical` | 0.9 | `signals` | does not beat | -0.39 | 0.974 | -0.43 | 62 | 165 |
| `cpi_medical` | 0.9 | `signals_supply` † ‡ | beats | +0.24 | 0.000 | +0.22 | 16 | 27 |
| `cpi_medical` | 0.9 | `garch` | does not beat | -1.08 | 1.000 | -1.20 | 62 | 205 |
| `cpi_medical` | 0.95 | `signals` | does not beat | -0.49 | 0.969 | -0.55 | 62 | 117 |
| `cpi_medical` | 0.95 | `signals_supply` † ‡ | beats | +0.27 | 0.001 | +0.33 | 16 | 21 |
| `cpi_medical` | 0.95 | `garch` | does not beat | -1.31 | 1.000 | -1.42 | 62 | 196 |
| `cpi_vehicle_repair` | 0.9 | `signals` | does not beat | -0.04 | 0.665 | -0.05 | 45 | 45 |
| `cpi_vehicle_repair` | 0.9 | `signals_supply` † | does not beat | +0.16 | 0.249 | +0.16 | 16 | 47 |
| `cpi_vehicle_repair` | 0.9 | `garch` | does not beat | -0.15 | 0.994 | -0.23 | 45 | 23 |
| `cpi_vehicle_repair` | 0.95 | `signals` | does not beat | +0.10 | 0.197 | +0.04 | 45 | 22 |
| `cpi_vehicle_repair` | 0.95 | `signals_supply` † ‡ | beats | +0.38 | 0.098 | +0.35 | 16 | 29 |
| `cpi_vehicle_repair` | 0.95 | `garch` | beats | +0.09 | 0.039 | +0.06 | 45 | 16 |
| `ahe_private` | 0.9 | `signals` | does not beat | -0.01 | 0.627 | -0.02 | 42 | 46 |
| `ahe_private` | 0.9 | `signals_supply` † | does not beat | -0.66 | 0.954 | -0.38 | 17 | 56 |
| `ahe_private` | 0.9 | `garch` | does not beat | -0.70 | 1.000 | -1.07 | 42 | 12 |
| `ahe_private` | 0.95 | `signals` | does not beat | -0.01 | 0.574 | -0.02 | 42 | 30 |
| `ahe_private` | 0.95 | `signals_supply` † | does not beat | -0.61 | 0.936 | -0.21 | 17 | 39 |
| `ahe_private` | 0.95 | `garch` | does not beat | -0.51 | 0.988 | -0.97 | 42 | 5 |

† The supply-chain index has no vintages and is revised, so results using it are pseudo-real-time.

‡ See the section "A check made after the result": the same-rows check there was added after the scorecard was read and changes no label.
<!-- result:end -->

The count above the table and the labels in it are the published result, worded by the rules: no model
beats `own_history` on any of the three property targets or on `ahe_private`, and `signals` beats it nowhere.
Three of the four "beats" are `signals_supply`, on `cpi_medical` at the 0.9 and 0.95 quantiles and on
`cpi_vehicle_repair` at 0.95 (marked ‡). Every forecast behind them is pseudo-real-time, each rests on 16
windows that do not overlap, and the vehicle-repair one has p = 0.098, just under the threshold of a test
that rejects too often at this horizon. The two `cpi_medical` "beats" do not survive
[a check made after the result](#a-check-made-after-the-result); the `cpi_vehicle_repair` one does. The labels
are unchanged. The fourth "beats" is `garch` on `cpi_vehicle_repair` at 0.95, with a skill of +0.09 over 45
windows.

Five of the 36 p-values are below 0.10: the four "beats" and the one "beats only in 2021-22". If no model
were better than `own_history`, 3.6 of 36 would be expected below 0.10 at the nominal rate of 10%, and 4.3
to 6.5 at the 12 to 18% at which this test rejected in the package's simulation with no true difference at
this horizon. Five is inside that range. The 36 comparisons are not independent (the same targets, the same
benchmark, two neighbouring quantiles, models that share predictors), so the count can vary more than 36
independent tests would. Two of the five p-values, 0.000 and 0.001, are far smaller than chance would
readily give; they are the two `cpi_medical` results that do not survive the check below. This is not
evidence that the signals or a GARCH model add to a target's own history in general.

## A check made after the result

Added on 2026-12-21, two days after the scorecard was published and read on 2026-12-19. It is not part of the
design that was fixed beforehand. It changes no label and no existing column of
[results/scorecard.csv](results/scorecard.csv), and the wording rules are not applied to its numbers.

Why it was made. `signals_supply` is fitted only on the training rows where the supply-chain index exists,
which start in 1998. `own_history` is fitted on the target's full history. The published skill of
`signals_supply` against `own_history` therefore mixes two things: what the index adds, and what a shorter
and more recent estimation window does on its own.

What it does. At every origin, three benchmarks are refitted on the training rows where the index is not
missing, the rows `signals_supply` itself is fitted on: `own_history`, `signals` and `unconditional`.
`signals_supply` is then scored against each on the origins where it has a forecast: skill, the same
Diebold-Mariano p-value, and skill without 2021-22, at both horizons and for all six targets. The numbers
are in [results/same_rows_check.csv](results/same_rows_check.csv) (108 rows; `published_skill` repeats the
scorecard's figure for comparison). `tail-scorecard same-rows` writes it.

The outcome for the three `signals_supply` rows labelled "beats", 12 months ahead, against `own_history`,
each on 203 origins (16 windows):

| Target | Quantile | Published skill (benchmark on full history) | Published p | Same-rows skill | Same-rows p | Same-rows skill without 2021-22 |
|---|---|---|---|---|---|---|
| `cpi_medical` | 0.9 | +0.24 | 0.000 | -0.02 | 0.551 | +0.07 |
| `cpi_medical` | 0.95 | +0.27 | 0.001 | +0.08 | 0.369 | +0.26 |
| `cpi_vehicle_repair` | 0.95 | +0.38 | 0.098 | +0.50 | 0.056 | +0.50 |

The two `cpi_medical` "beats" do not survive the check. Against an `own_history` fitted on the same rows the
skill is -0.02 at the 0.9 quantile and +0.08 at 0.95, with p-values of 0.551 and 0.369: not distinguishable
from zero. Against `signals` fitted on the same rows, the model that differs from `signals_supply` only by
the index, the skill is negative at both quantiles (-0.07 and -0.12). On these numbers the published
`cpi_medical` skill came from the shorter estimation window, not from the supply-chain index. At the 0.95
quantile the same-rows skill without 2021-22 is +0.26, on 168 origins; the file gives no p-value for that
subsample. Against same-rows `signals` the skill without 2021-22 is about zero and negative (-0.02), so the
+0.26 against `own_history` is not from the index.

The `cpi_vehicle_repair` "beats" at 0.95 survives it. The same-rows skill is +0.50 with p = 0.056, and +0.50
without 2021-22; against `signals` on the same rows it is +0.49 (p = 0.036), and +0.28 without 2021-22. The
earlier limits on this row still hold: 16 windows, pseudo-real-time forecasts, a 0.95 forecast exceeded at 29
of 203 origins, and a test that rejects too often at this horizon. At the 0.9 quantile, where the published
label is "does not beat", the same-rows skill is +0.30 with p = 0.107.

For the other four targets no 12-month comparison at the 0.9 or 0.95 quantile against same-rows `own_history`
has a p-value below 0.10.

This check was chosen after the result was seen, which the published comparisons were not. It is reported as
a disclosure about three rows of the table, not as a new result, and the labels in the table and in the
scorecard stay as published.

## How to read the scorecard

The table above is a part of [results/scorecard.csv](results/scorecard.csv): the 12-month horizon, the 0.9
and 0.95 quantiles, and `signals`, `signals_supply` and `garch` against `own_history`. The file has all 360
rows: six targets, two horizons (3 and 12 months), three quantiles (0.5, 0.9, 0.95), five models and two
samples, with skill and p-value against both benchmarks.

The models:

| Model | What it is |
|---|---|
| `unconditional` | The quantiles of the target's past changes over the same horizon. A benchmark. |
| `own_history` | Quantile regression on the target's own 12-month and 3-month changes. The benchmark in the table. |
| `signals` | `own_history` plus the unemployment rate and the 12-month change in the oil price. |
| `signals_supply` | `signals` plus the Global Supply Chain Pressure Index. |
| `garch` | AR(1) with GARCH(1,1) Student-t errors on the monthly changes, simulated ahead (5,000 paths). |

The columns:

- **Skill** is one minus the ratio of the model's mean pinball loss to the benchmark's, on the origins (the
  forecast dates) at which both were scored. Above zero, the model's loss is lower. It has no lower bound: a
  skill of -1.08 is a loss about twice the benchmark's. `signals_supply` is scored only from 2009 on, so its
  skill is measured on a different and much shorter period than the other models' for the same target.
  It is also fitted on a shorter history than the benchmark it is compared with; see
  [a check made after the result](#a-check-made-after-the-result).
- **The benchmark is not always the harder one.** Skill "against `own_history`" is a high bar only where
  `own_history` is itself better than `unconditional`. On the two producer-price targets it is not, 12 months
  ahead: the full-sample skill of `own_history` against `unconditional` (`skill_vs_unconditional`) is -0.04
  at the 0.9 quantile and -0.13 at 0.95 for `ppi_construction_materials`, and -0.09, -0.12 and -0.05 at the
  0.5, 0.9 and 0.95 quantiles for `ppi_resi_inputs_goods`. It is above zero for `ppi_construction_materials`
  at the 0.5 quantile 12 months ahead (+0.03) and at all three quantiles 3 months ahead (+0.05 to +0.11),
  and for `ppi_resi_inputs_goods` 3 months ahead at 0.9 and 0.95 (+0.06 and +0.05) but not at 0.5 (-0.04).
  On the other four targets it is above zero everywhere (+0.11 to +0.58). So for the twelve
  producer-price rows of the table, a positive skill against `own_history` is a low bar: it can be met by a
  model that is still worse than the quantiles of past changes. The file has `skill_vs_unconditional` for
  every row.
- **p-value** is the one-sided Diebold-Mariano p-value that the model's mean loss is lower than the
  benchmark's; a small value favours the model. At 12 months the test rejects too often: in the package's own
  simulation with no true difference, 12 to 18% of p-values fall below 0.10 where 10% would be correct (see
  [docs/DEVIATIONS.md](docs/DEVIATIONS.md)). A p just under 0.10 at 12 months is weaker evidence than it
  looks. One label turns on this: see [repeated windows](#repeated-windows) below.
- **Samples.** `full` is every scored forecast. `ex_2021_22` leaves out every forecast whose outcome window
  touches 2021-01 to 2022-12. "Skill without 2021-22" is the skill in the second; it shows whether a result
  rests on that one episode.
- **Windows** (`n_windows`) is the number of scored origins divided by the horizon, rounded down: the number
  of windows that do not overlap. Forecasts are made every month, so consecutive 12-month windows share 11
  months and are far from independent. The window count is roughly the number of independent observations,
  not the number of origins. In the table it is between 16 and 62. A 0.95 quantile is exceeded about once in
  20 independent windows, so 16 to 19 windows (every `signals_supply` row and every `ppi_resi_inputs_goods`
  row) is very little evidence about it, whatever the p-value says.
- **Exceedances** is the number of scored origins at which the outcome was above the forecast. For a
  calibrated forecast it is about 10% of the origins at the 0.9 quantile and 5% at 0.95; `hit_rate` and
  `coverage_p` in the file give the share and a test of it. A low loss does not imply good coverage. The
  0.95 forecast of `garch` for `ahe_construction` was exceeded at 1 of 708 origins and the one for
  `cpi_medical` at 196 of 755. The `signals_supply` forecasts that "beat" on `cpi_vehicle_repair` at 0.95,
  all of them pseudo-real-time (†), were exceeded at 29 of 203 origins, 14% where 5% is the aim.
- `n_missing` counts the forecasts a model could not make, `n_reordered` the origins at which its quantile
  forecasts crossed and were sorted, and `share_vintage` the share of its scored forecasts made from real-time
  vintages (see below).

## Charts

In all three charts `signals_supply` is marked † as in the table: the supply-chain index has no vintages and
is revised, so every `signals_supply` bar, dot and line is a pseudo-real-time result (see
[the real-time design](#the-real-time-design-and-its-limits)).

![Skill against own_history by target and model, 12 months ahead, full sample](results/skill.png)

Full-sample skill against `own_history` at the 12-month horizon, one bar per model and one panel per
quantile; bars to the left of zero are models with a higher loss than the benchmark. The two panels have
different horizontal scales. The `signals_supply` bars (†) are pseudo-real-time, the three that are "beats"
included; two of those three do not survive [a check made after the result](#a-check-made-after-the-result).

![Skill with and without 2021-22, 12 months ahead](results/skill_with_and_without_2021_22.png)

The same skill in the full sample (dot) and with 2021-22 left out (circle); a long line between the two means
the result depends on that episode. The `signals_supply` rows (†) are pseudo-real-time.

![ppi_construction_materials: 0.9 quantile forecasts and the outcome, 12 months ahead](results/forecast_vs_outcome.png)

The 0.9 quantile forecasts of all five models for `ppi_construction_materials` 12 months ahead, against the
outcome (black). The `signals_supply` line (†, pseudo-real-time) starts with the outcome of December 2009,
its first 12-month forecast, and it and `signals` at times forecast far above anything that happened.

## What the targets are and are not

Six monthly, not seasonally adjusted US indices from FRED, in two families. The forecast is of the log change
of the index, in per cent, from the last month known at the origin to 3 or 12 months later.

| Key | Family | Series | FRED code |
|---|---|---|---|
| `ppi_construction_materials` | property | Producer prices, construction materials | `WPUSI012011` |
| `ppi_resi_inputs_goods` | property | Producer prices, goods inputs to residential construction | `WPUIP2311001` |
| `ahe_construction` | property | Average hourly earnings, construction, production and nonsupervisory | `AHECONS` |
| `cpi_medical` | casualty | Consumer prices, medical care | `CPIMEDNS` |
| `cpi_vehicle_repair` | casualty | Consumer prices, motor vehicle maintenance and repair | `CUUR0000SETD` |
| `ahe_private` | casualty | Average hourly earnings, total private, production and nonsupervisory | `CEU0500000008` |

These are public cost indices: proxies for the economic part of claims inflation, the prices and wages that
go into rebuilding a house, repairing a car or paying for treatment. They are not insurance claims data. They
say nothing about litigation, claims handling, policyholder behaviour or any other trend in claims that is
not a price or a wage. A result here is a result about forecasting these indices.

The registry ([src/tail_scorecard/data/registry.csv](src/tail_scorecard/data/registry.csv)) names the series.
One code was changed after the live check of the series: the candidate code for `ahe_construction` does not
exist on FRED and was replaced by `AHECONS` (see [docs/DEVIATIONS.md](docs/DEVIATIONS.md)). No target was
dropped for a short history ([results/notes.csv](results/notes.csv) is empty).

## The real-time design, and its limits

At each month end from the point where a target has 240 months of data, the backtest rebuilds every series as
it was known on that day, builds the training panel from those series alone, and forecasts. Outcomes are
taken afterwards from the latest data. A model needs 120 complete training rows; a forecast it cannot make is
kept as missing and counted.

"As it was known on that day" holds only where FRED's archive has vintages. A forecast made on or after the
first vintage date of the target and of every predictor the model uses is read from the vintages. A forecast
made before that uses the latest, revised data, cut off one month before the forecast date to allow for the
publication lag. That is pseudo-real-time: the timing is right, the revisions are not. First vintage dates in
FRED's archive, read from the API on 2026-12-19, and the share of scored 12-month forecasts that are
real-time (`share_vintage` in the scorecard, full sample):

| Target | Code | First vintage | `unconditional`, `own_history`, `garch` | `signals` | `signals_supply` |
|---|---|---|---|---|---|
| `ppi_construction_materials` | `WPUSI012011` | 2015-03-13 | 18% | 16% | 0% |
| `ppi_resi_inputs_goods` | `WPUIP2311001` | 2015-03-13 | 55% | 47% | 0% |
| `ahe_construction` | `AHECONS` | 2014-03-07 | 20% | 16% | 0% |
| `cpi_medical` | `CPIMEDNS` | 2009-02-26 | 27% | 15% | 0% |
| `cpi_vehicle_repair` | `CUUR0000SETD` | 2011-04-15 | 32% | 20% | 0% |
| `ahe_private` | `CEU0500000008` | 2011-03-04 | 35% | 22% | 0% |

The predictors: the unemployment rate (`UNRATE`) has vintages from 1960-03-15 and the oil price (`WTISPLC`)
only from 2016-10-13, so no `signals` forecast is real-time before the end of October 2016.

`UNRATE` is seasonally adjusted ([results/series_checked.csv](results/series_checked.csv)); the other seven
FRED series are not. The design prefers series that are not seasonally adjusted, and for this predictor the
adjusted one was used. Seasonally adjusted data are revised every year when new seasonal factors are
estimated. Each series is read on its own: from its vintages at every origin on or after its first vintage
date, whatever the mode of the forecast as a whole. The vintages of `UNRATE` begin on 1960-03-15 and the
first origin of any target is 1963-01-31, so the unemployment rate is read as it stood at the origin,
seasonal revisions included, in every forecast. The seasonal adjustment itself is still a departure from the
design's preference.

The thin vintage coverage is a material limit on the words "real time". Only for `ppi_resi_inputs_goods`, and there not for
`signals`, is more than half of the scored forecasts real-time. No forecast made before 2009-02-26 is, for
any target, so the long histories that give the window counts their size are pseudo-real-time.

The supply-chain caveat is stronger. The Global Supply Chain Pressure Index of the Federal Reserve Bank of
New York has no vintages at all and its history is revised when it is re-estimated, so every `signals_supply`
forecast is pseudo-real-time: it uses values of the index that were not available in that form at the time.
The index starts in 1998-01, so `signals_supply` has no 12-month forecast before 2009-01 (hence its large
`n_missing`) and is scored on 203 or 204 origins, 16 or 17 windows. All three `signals_supply` "beats" carry
both limits, and two of them do not survive [a check made after the result](#a-check-made-after-the-result).

### A missing month

The October 2025 value of both consumer-price targets, `cpi_medical` and `cpi_vehicle_repair`, is missing in
FRED: the latest vintage has no value for 2025-10, while September and November 2025 are there. Nothing was
filled in. Three things follow for these two targets. The 12-month forecast made at the origin 2024-11-30
and the 3-month forecast made at 2025-08-31 have no outcome and are not scored. `own_history`, `signals` and
`signals_supply`, which need the 3-month and 12-month changes at the last known month, have no forecast at
the origins 2026-02-28 and 2026-11-30 (`n_missing`). And `signals_supply` is scored on 203 origins 12 months
ahead for these two targets where the other four have 204, the difference being the origin 2024-11-30. The
October 2025 value of `UNRATE` is missing as well; no forecast of another target is missing because of it.

### Repeated windows

When FRED's archive shows no new month of the target between two month ends, the backtest forecasts the same
window, from the same last known month to the same outcome month, again at the next origin, and scores it
again. This happens for 13 pairs of target and origin (five for `ppi_construction_materials`, four for
`ppi_resi_inputs_goods`, one for each other target; in 2015, in the first months of the producer-price
archive, and in late 2025, when releases were late): 390 of the 105,660 forecast rows, all of them scored.
The models that use only the target give the identical forecast both times.

One label is sensitive to it. For `garch` against `own_history` on `ppi_resi_inputs_goods`, 12 months ahead
at the 0.9 quantile, the scorecard as built has a skill of +0.32 on 235 origins with p = 0.103: "does not
beat". Scoring each window once (the first origin of each; keeping the last gives the same numbers) leaves
231 origins, a skill of +0.33 and p = 0.099; the skill without 2021-22 is then -0.15, so under the same
rules that would read "beats only in 2021-22". The published label is unchanged, "does not beat": the
scorecard was built with the repeated windows and is left as built. The p-value sits on the threshold either
way.

## Second application: growth at risk and the credit perimeter

The second application (`--app eu-growth`) asks two things of European countries, out of sample: when a credit
measure is used to warn of the 10th percentile of GDP growth 4 and 12 quarters ahead, does it add to financial
stress and growth's own history, and does credit from all lenders do better than bank credit? Six comparisons are
labelled, by the rules in [docs/READING-RULES-eu-growth.md](docs/READING-RULES-eu-growth.md), which were fixed and
published before any backtest of this application on real data. The block below is written by `tail-scorecard --app
eu-growth report` from the scorecard, not by hand.

The panel is 16 countries: Austria, Belgium, the Czech Republic, Denmark, Finland, France, Germany, Greece,
Hungary, Italy, the Netherlands, Poland, Portugal, Spain, Sweden and the United Kingdom. The first origin is the
end of 1992 for 4 quarters and the end of 1994 for 12, with ten countries; the others join as they reach 60
quarters of data. The backtest is not real time. GDP comes from the OECD, which keeps no archive, so every forecast
uses today's revised GDP cut off by a publication lag; the stress index is read the same way; only the credit
ratios are read as they stood at the origin, and only from 2016.

<!-- eu-growth:start -->
Of the 6 labelled comparisons at the 0.10 quantile: 0 "beats", 0 "beats only with 2008-13", 0 "beats only with 2020-21", 0 "beats only with both episodes" and 6 "does not beat".

| Horizon | Model | Against | Label | Skill | Statistic | p-value | Rule of the test | Skill without 2020-21 | Skill without 2008-13 |
|---|---|---|---|---|---|---|---|---|---|
| 4 quarters | `bank_credit` | `stress` | does not beat | +0.01 | -0.50 | 0.310 | statistic < critical_value | +0.05 | -0.01 |
| 4 quarters | `total_credit` | `stress` | does not beat | +0.00 | -0.02 | 0.493 | statistic < critical_value | +0.04 | -0.01 |
| 4 quarters | `total_credit` | `bank_credit` | does not beat | -0.01 | +0.95 | 0.828 | statistic < critical_value | -0.01 | -0.01 |
| 12 quarters | `bank_credit` | `stress` | does not beat | +0.03 | -0.40 | 0.344 | statistic < critical_value | +0.10 | -0.05 |
| 12 quarters | `total_credit` | `stress` | does not beat | -0.00 | +0.04 | 0.515 | statistic < critical_value | +0.07 | -0.10 |
| 12 quarters | `total_credit` | `bank_credit` | does not beat | -0.04 | +1.14 | 0.871 | statistic < critical_value | -0.04 | -0.06 |

| Horizon | Model | Against | Windows | Median countries | GDP from vintages | Credit from vintages | Both from vintages |
|---|---|---|---|---|---|---|---|
| 4 quarters | `bank_credit` | `stress` | 33 | 13 | 0% | 36% | 0% |
| 4 quarters | `total_credit` | `stress` | 33 | 13 | 0% | 36% | 0% |
| 4 quarters | `total_credit` | `bank_credit` | 33 | 13 | 0% | 36% | 0% |
| 12 quarters | `bank_credit` | `stress` | 9 | 12 | 0% | 33% | 0% |
| 12 quarters | `total_credit` | `stress` | 9 | 12 | 0% | 33% | 0% |
| 12 quarters | `total_credit` | `bank_credit` | 9 | 12 | 0% | 33% | 0% |

Windows are those that do not overlap: the origins scored, divided by the horizon. The last three columns are shares of the scored forecasts of the full sample: those whose GDP, those whose two credit ratios, and those whose GDP and credit ratios alike were read as they stood at the origin. The others use the latest, revised values with a publication lag. The stress index has no archive and is read that way in every forecast; so is GDP, which comes from the OECD without an archive. No forecast is real time in all of its inputs.
<!-- eu-growth:end -->

None of the six comparisons earns "beats". Over the full sample the credit models score within a few hundredths of
the stress model at both horizons, and total credit scores no better than bank credit. The two reduced samples pull
in opposite directions. Without 2020-21 the credit models do better against stress (bank credit by 0.05 at 4
quarters); without 2008-13 both do no better than stress at either horizon (skill between -0.01 and -0.10). The
rules test the full sample only, and there the statistic of bank credit against stress at 4 quarters is -0.50
against a critical value of -1.58. The test rejected too often in the simulation the rules prescribe (15% where 10%
is meant), so the simulated critical value was used for every label, as
[results/eu_growth/test_size.csv](results/eu_growth/test_size.csv) shows. At 12 quarters there are 9 windows that
do not overlap, which is little to test on.

The benchmark of the labels is itself weak at the long horizon. At 12 quarters the stress model scores below
`unconditional`, each country's own past quantile with no predictor at all, and so do `own_history` and total
credit; only bank credit is above it, by 0.01. At 4 quarters every model but `garch` is above `unconditional`.
Skill against `unconditional` at the 0.10 quantile, full sample, from
[results/eu_growth/scorecard.csv](results/eu_growth/scorecard.csv); none of these comparisons is labelled:

| Model | 4 quarters | 12 quarters |
|---|---|---|
| `own_history` | +0.04 | -0.02 |
| `stress` | +0.06 | -0.02 |
| `bank_credit` | +0.07 | +0.01 |
| `total_credit` | +0.06 | -0.03 |
| `garch` | -0.04 | -0.32 |

The full scorecard, with every quantile and sample and each model against the three benchmarks, is
[results/eu_growth/scorecard.csv](results/eu_growth/scorecard.csv);
[by_country.csv](results/eu_growth/by_country.csv) has the scores country by country, without labels, and
[scorecard_all_countries.csv](results/eu_growth/scorecard_all_countries.csv) repeats the scorecard with Ireland and
Luxembourg added, also without labels. The charts are [skill.png](results/eu_growth/skill.png),
[credit_measures.png](results/eu_growth/credit_measures.png) and
[forecast_vs_outcome.png](results/eu_growth/forecast_vs_outcome.png).

Two limits of the data, set out in [docs/DEVIATIONS.md](docs/DEVIATIONS.md):

- GDP has no vintages, and before the mid-1990s most of its quarters are the OECD's own estimates. The Greek ones
  move by more than 5 per cent in a quarter 15 times before 1995.
- Ten countries of the European Union are missing because FRED has no BIS credit series for them: Bulgaria,
  Croatia, Cyprus, Estonia, Latvia, Lithuania, Malta, Romania, Slovakia and Slovenia. Ireland and Luxembourg are
  left out of the labels by the rules.

The bank credit series is titled "by Banks" on FRED. The BIS describes bank credit as credit extended by domestic
banks to the private non-financial sector, and total credit as financing from all sources, including domestic
banks, other domestic financial corporations, non-financial corporations and non-residents ([BIS, Credit to the
non-financial sector](https://data.bis.org/topics/TOTAL_CREDIT)). So the two models compare what the rules say they
compare.

### Added after the result (2026-12-31)

After the scorecard was read, one more thing was measured: how closely the two credit measures move together in
each country. `tail-scorecard --app eu-growth credit-comovement` takes the 8-quarter change of the bank credit
ratio and of the total credit ratio, in their latest values, and gives for each country of the main panel their
correlation and the mean absolute gap between them, in 1996-2013 and from 2014 to 2026Q2. The function is
`tail_scorecard.eu_growth.comovement.credit_comovement`; the numbers are in
[results/eu_growth/credit_comovement.csv](results/eu_growth/credit_comovement.csv). It reads no forecast and
changes no score and no label.

| Country | Correlation, 1996-2013 | Correlation, 2014 on | Gap, 1996-2013 | Gap, 2014 on |
|---|---|---|---|---|
| AT | +0.52 | +0.86 | 3.6 | 3.7 |
| BE | -0.08 | +0.66 | 12.4 | 11.0 |
| CZ | +0.87 | +0.43 | 3.5 | 2.4 |
| DE | +0.76 | +0.97 | 3.7 | 2.3 |
| DK | +0.90 | +0.53 | 6.5 | 7.2 |
| ES | +0.93 | +0.95 | 6.2 | 4.7 |
| FI | +0.84 | +0.67 | 5.2 | 4.6 |
| FR | +0.81 | +0.91 | 3.4 | 6.4 |
| GB | +0.72 | +0.95 | 6.3 | 6.2 |
| GR | +0.91 | +0.31 | 2.0 | 8.9 |
| HU | +0.95 | +0.81 | 6.1 | 6.1 |
| IT | +0.83 | +0.92 | 3.1 | 2.7 |
| NL | +0.52 | +0.26 | 9.1 | 14.6 |
| PL | +0.86 | +0.97 | 3.5 | 1.9 |
| PT | +0.80 | +0.92 | 5.4 | 5.0 |
| SE | +0.84 | +0.88 | 8.2 | 8.1 |
| Median | +0.83 | +0.87 | 5.3 | 5.6 |

The gap is in points of GDP. The median correlation is 0.83 in the first period and 0.87 in the second; a run made
outside this repository got 0.84 and 0.87. The correlation is higher in the second period in 10 of the 16 countries
and lower in 6, most of all in Greece, the Czech Republic and Denmark; the median gap is about the same, 5.3 and
5.6 points. The periods were chosen after the result and the numbers are descriptive: no test is made of them.

## How to run it

Python 3.10 or later. The source data are not in the repository; `fetch` downloads them with your own free
FRED API key, read from the environment variable `FRED_API_KEY` and from nowhere else.

```sh
pip install -e ".[dev]"
export FRED_API_KEY=...        # your own key

tail-scorecard check-series    # compare each FRED series' metadata with the registry
tail-scorecard fetch           # every vintage of every series, into a local cache
tail-scorecard backtest        # the walk-forward backtest on the cached series
tail-scorecard score           # results/scorecard.csv
tail-scorecard same-rows       # results/same_rows_check.csv, the check made after the result
tail-scorecard report          # the charts, and the result block of this README
```

`tail-scorecard all` runs the six in that order and stops at the first that fails. `report` adds the ‡ marks
and their footnote only when `results/same_rows_check.csv` exists, so `same-rows` comes before it. `--data DIR`
and `--results DIR` move the cache and the results; `backtest --targets KEY ...` runs a subset of the targets.
`backtest` refuses to run unless `docs/READING-RULES.md` is committed and unmodified. `report` replaces only
the text between the result markers of `README.md`. The tests (`pytest`) use synthetic data and need neither
a key nor a network.

A rerun on a later date will not reproduce the numbers exactly: there are more months, and the pseudo-real-time
forecasts use whatever the latest revision is on the day of the fetch.

The second application has its own commands, cache (`data/eu_growth`) and results (`results/eu_growth`), and does
not touch the first one's. Its GDP comes from the OECD and its stress index from the ECB, without a key; its credit
series need the FRED key.

```sh
tail-scorecard --app eu-growth check-series   # compare each series with the registry
tail-scorecard --app eu-growth fetch
tail-scorecard --app eu-growth backtest       # refuses unless docs/READING-RULES-eu-growth.md is committed
tail-scorecard --app eu-growth score          # the scorecards, test_size.csv, by_country.csv
tail-scorecard --app eu-growth report         # the charts, and its result block of this README
```

`--app` comes before the command. `tail-scorecard --app eu-growth all` runs the five in that order; `find-series`
lists candidate series and writes no registry, and `credit-comovement` writes the check added after the result.
Neither is a step of `all`.

## The wording rules

The words "beats", "beats only in 2021-22" and "does not beat" follow
[docs/READING-RULES.md](docs/READING-RULES.md):

- "beats": skill above zero with a test p-value below 0.10 in the full sample, and skill still above zero
  when 2021-22 is left out.
- "beats only in 2021-22": the first holds and the second does not.
- "does not beat": anything else.

The rules were committed and pushed publicly on 2026-12-19, in commit
[`2169e4b`](https://github.com/pafiedor/tail-scorecard/commit/2169e4b9ed8fd662dee862e42cecafd6fd007a33),
before any backtest on real data, and the file has not been changed since. The result block is written by
`tail-scorecard report` from the scorecard by those rules, not by hand.

## Deviations

[docs/DEVIATIONS.md](docs/DEVIATIONS.md) records, with date and reason, the departures from the design and
the properties of it found so far that a reader should have. In short:

- `pyarrow` was added to the dependencies, for the cache.
- The FRED endpoints were checked against the documentation; no change of method.
- The code for `ahe_construction` was changed to `AHECONS` after the live series check.
- A quantile regression that stops at the solver's iteration limit gives a forecast. This was decided on
  in-sample fit only, before any score was read.
- `signals_supply` has no forecast before 2008 (3-month horizon) or 2009 (12-month horizon), because the
  supply-chain index starts in 1998.
- The Diebold-Mariano test rejects too often at 12 months. The method and the threshold were not changed.
- The same-rows check was added after the scorecard was read. It changes no label.
- Most forecasts are pseudo-real-time, and every `signals_supply` forecast is.
- The October 2025 value of the two consumer-price targets is missing in FRED.
- `UNRATE` is seasonally adjusted.
- A window is forecast and scored twice when the archive shows no new month; one label is sensitive to it.
- Five of the 36 p-values are below 0.10, about what chance alone would give with this test.
- `own_history` scores below `unconditional` 12 months ahead on both producer-price targets.
- The second application sets its test threshold by a recipe fixed in its rules, not as a number, and its first
  origin for each horizon.
- Its GDP was moved from FRED to the OECD before any backtest, for the history. The cost is that GDP has no
  vintages.
- Four checks of that GDP series are recorded: against the national-currency series, large quarterly changes,
  Germany before 1991, and the publication lag.
- How closely the two credit measures move together was measured after the result; it changes no label.
- That the "by Banks" series is credit from domestic banks was confirmed from the BIS's own description.
- A series whose source has no archive is read with its lag at every origin.

## What is not included

- Full predictive densities: three quantiles only.
- Machine-learning quantile models.
- Insurance claims data.
- The ten countries of the European Union for which FRED has no BIS credit series.
- A table or chart of current forecasts by country.
- A dashboard.
- The source data. Run `fetch` with your own key.

## Licence and citation

Code: MIT (see [LICENSE](LICENSE)). Results in `results/`: CC BY 4.0, with one exception. The chart
`results/eu_growth/credit_measures.png` is outside CC BY: it shows BIS statistics, used under the BIS's terms
(https://www.bis.org/terms_statistics.htm). The series themselves are not in the repository.

To cite: Paweł Fiedor, *tail-scorecard*, version 0.1.0, 2026. https://github.com/pafiedor/tail-scorecard
