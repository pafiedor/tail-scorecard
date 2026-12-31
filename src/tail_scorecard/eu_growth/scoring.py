"""Scoring the country panel: one loss per origin, the test and its measured size, and the scorecard.

Countries are not independent observations. At each origin the pinball losses of a model and of a benchmark are
averaged across the countries both forecast, and skill and the Diebold-Mariano test of the package
(`tail_scorecard.scoring`) are computed on that one series per comparison. Before its p-value is used, the test
is simulated with no true difference at the dimensions of the comparison (`simulate_size`); if it rejects too
often, the simulated critical value replaces the p-value (`passes`). The rules are in
docs/READING-RULES-eu-growth.md.
"""

from statistics import NormalDist

import numpy as np
import pandas as pd

from tail_scorecard.eu_growth.verdict import verdict
from tail_scorecard.scoring import MIN_DM_PAIRS, dm_test, pinball, t_statistic, touches

LABELLED = (("bank_credit", "stress"), ("total_credit", "stress"), ("total_credit", "bank_credit"))
LABEL_QUANTILE = 0.10
BENCHMARKS = ("stress", "own_history", "unconditional")  # every model is also scored against each of these
COVID = ("2020Q1", "2021Q4")
GFC = ("2008Q1", "2013Q4")
SAMPLES = ("full", "ex_2020_21", "ex_2008_13")
EPISODES = {"ex_2020_21": COVID, "ex_2008_13": GFC}
P_THRESHOLD = 0.10  # the nominal level of the test, and the percentile of the simulated critical value
SIZE_LIMIT = 0.12
SIZE_REPS = 2000
SIZE_SEED = 20261230
ERROR_PERSISTENCE = 0.9  # of a simulated forecaster's error, from one origin to the next
ERROR_SCALE = 0.3  # its stationary standard deviation, as a share of the outcome's
RULE_P = "p < 0.10"
RULE_CRITICAL = "statistic < critical_value"
RULE_NONE = "no test"

LOSS_COLUMNS = ["model", "benchmark", "n_countries"]
SCORECARD_COLUMNS = [
    "horizon",
    "quantile",
    "model",
    "benchmark",
    "sample",
    "n_origins",
    "n_windows",
    "n_countries",
    "skill",
    "statistic",
    "p",
    "label",
]
TEST_SIZE_COLUMNS = [
    "horizon",
    "quantile",
    "model",
    "benchmark",
    "n_origins",
    "n_countries",
    "reps",
    "seed",
    "rejection_rate",
    "critical_value",
    "rule",
]
BY_COUNTRY_COLUMNS = ["country", "horizon", "quantile", "model", "benchmark", "n_origins", "skill"]
COMPARISON_COLUMNS = ["horizon", "quantile", "model", "benchmark", "sample"]  # what names a row of the scorecard
SHARE_COLUMNS = ["share_gdp_vintage", "share_credit_vintage", "share_vintage"]


def origin_losses(forecasts: pd.DataFrame, model: str, benchmark: str, quantile: float) -> pd.DataFrame:
    """The mean pinball loss of `model` and of `benchmark` at each origin, and the number of countries in it.

    `forecasts` are forecasts with outcomes of one horizon. At an origin the mean is over the countries for which
    both have a forecast of `quantile` and the outcome is known; an origin with no such country has no row, so
    an origin whose outcome is not known yet is not counted by anything that follows: skill, the test, the
    windows, the limit of 30 origins or the simulation. The index is `origin`, in order; the columns are `model`,
    `benchmark` and `n_countries`.
    """
    rows = forecasts[np.isclose(forecasts["quantile"], quantile)]
    if "horizon" in rows and rows["horizon"].nunique() > 1:
        raise ValueError("origin_losses takes the forecasts of one horizon")
    rows = rows.dropna(subset=["forecast", "outcome"])
    rows = rows.assign(loss=pinball(rows["outcome"], rows["forecast"], quantile))
    keys = ["origin", "country"]
    both = rows.loc[rows["model"] == model, [*keys, "loss"]].merge(
        rows.loc[rows["model"] == benchmark, [*keys, "loss"]],
        on=keys,
        suffixes=("_model", "_benchmark"),
        validate="one_to_one",
    )
    by_origin = both.groupby("origin")
    losses = pd.DataFrame(
        {
            "model": by_origin["loss_model"].mean(),
            "benchmark": by_origin["loss_benchmark"].mean(),
            "n_countries": by_origin.size(),
        }
    )
    return losses[LOSS_COLUMNS]


def _skill(losses: pd.DataFrame) -> float:
    """One minus the ratio of the mean loss of the model to that of the benchmark; NaN when there is none."""
    if losses.empty or losses["benchmark"].mean() == 0:
        return np.nan
    return float(1 - losses["model"].mean() / losses["benchmark"].mean())


def compare(losses: pd.DataFrame, horizon: int) -> dict:
    """Skill and the test of the model against the benchmark, on the output of `origin_losses`.

    `skill` is one minus the ratio of the mean losses. `statistic` is `scoring.t_statistic` of the loss of the
    model less that of the benchmark, so a negative value favours the model, and `p` is the one-sided
    Diebold-Mariano p-value (`scoring.dm_test`): small favours the model, NaN under 30 origins. `n_origins` is
    the number of origins, `n_windows` is `n_origins // horizon`, the windows that do not overlap, and
    `n_countries` is the median number of countries at an origin.
    """
    model = losses["model"].to_numpy(dtype=float)
    benchmark = losses["benchmark"].to_numpy(dtype=float)
    n_origins = len(losses)
    return {
        "skill": _skill(losses),
        "statistic": t_statistic(model - benchmark, horizon),
        "p": dm_test(model, benchmark, horizon),
        "n_origins": n_origins,
        "n_windows": n_origins // horizon,
        "n_countries": float(losses["n_countries"].median()) if n_origins else np.nan,
    }


def _forecast_errors(rng: np.random.Generator, periods: int, scale: float) -> np.ndarray:
    """A first-order autoregression with mean zero and a stationary standard deviation of `scale`."""
    shocks = rng.standard_normal(periods)
    errors = np.empty(periods)
    errors[0] = shocks[0]
    innovation = np.sqrt(1 - ERROR_PERSISTENCE**2)
    for i in range(1, periods):
        errors[i] = ERROR_PERSISTENCE * errors[i - 1] + innovation * shocks[i]
    return scale * errors


def simulate_size(
    n_origins: int, horizon: int, n_countries: int, reps: int = SIZE_REPS, seed: int = SIZE_SEED
) -> tuple[float, float]:
    """How often the test rejects at a nominal 10% when there is no true difference, and its 10% critical value.

    Returns the share of `reps` simulated comparisons with `p < 0.10`, and the 10th percentile of their
    statistics. Each comparison has the given dimensions and is put through `compare`'s test at the 0.10 quantile.
    Quarterly shocks are a common factor plus a country shock, both standard normal; the outcome at an origin is
    the sum of a country's shocks over the next `horizon` quarters, so the windows of neighbouring origins
    overlap. Each of two forecasters reports the true 0.10 quantile of the outcome plus its own error, the same
    for every country: an autoregression across origins with coefficient 0.9 and a stationary standard deviation
    of 0.3 times the outcome's. The two errors are independent, so neither forecaster is better.

    The result is the same for the same arguments. NaN, NaN under 30 origins (`scoring.MIN_DM_PAIRS`), where the
    test has no p-value and so no rejection rate, or without a country: nothing is simulated.
    """
    if n_origins < MIN_DM_PAIRS or n_countries < 1 or reps < 1:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    quarters = n_origins + horizon - 1
    outcome_sd = np.sqrt(2 * horizon)
    true_quantile = outcome_sd * NormalDist().inv_cdf(LABEL_QUANTILE)
    statistics, p_values = np.empty(reps), np.empty(reps)
    for rep in range(reps):
        common = rng.standard_normal(quarters)
        own = rng.standard_normal((quarters, n_countries))
        total = np.vstack([np.zeros(n_countries), np.cumsum(common[:, None] + own, axis=0)])
        outcome = total[horizon:] - total[:-horizon]  # one row per origin, one column per country
        first = true_quantile + _forecast_errors(rng, n_origins, ERROR_SCALE * outcome_sd)
        second = true_quantile + _forecast_errors(rng, n_origins, ERROR_SCALE * outcome_sd)
        loss_first = pinball(outcome, first[:, None], LABEL_QUANTILE).mean(axis=1)
        loss_second = pinball(outcome, second[:, None], LABEL_QUANTILE).mean(axis=1)
        statistics[rep] = t_statistic(loss_first - loss_second, horizon)
        p_values[rep] = dm_test(loss_first, loss_second, horizon)
    if np.isnan(statistics).all():
        return np.nan, np.nan
    return float(np.mean(p_values < P_THRESHOLD)), float(np.nanquantile(statistics, P_THRESHOLD))


def passes(statistic: float, p: float, rate: float, critical: float) -> bool:
    """Whether the test passes: `p < 0.10`, or `statistic < critical` when the test rejects too often.

    `rate` and `critical` are the output of `simulate_size`. The p-value is used when `rate` is at most
    `SIZE_LIMIT`, the simulated critical value otherwise. False when any of the four is missing.
    """
    if np.isnan([statistic, p, rate, critical]).any():
        return False
    if rate <= SIZE_LIMIT:
        return bool(p < P_THRESHOLD)
    return bool(statistic < critical)


def _in_sample(rows: pd.DataFrame, sample: str) -> np.ndarray:
    """Whether each forecast is in `sample`: not one whose window touches the episode the sample leaves out.

    The window is the quarters after `base_quarter` up to and including `outcome_quarter`.
    """
    if sample == "full":
        return np.ones(len(rows), dtype=bool)
    episode_first, episode_last = (pd.Period(quarter, freq="Q") for quarter in EPISODES[sample])
    first = pd.PeriodIndex(rows["base_quarter"], freq="Q") + 1
    last = pd.PeriodIndex(rows["outcome_quarter"], freq="Q")
    return ~touches(first, last, episode_first, episode_last)


def _pairs(models: list[str]) -> list[tuple[str, str]]:
    """The labelled comparisons, then each of `models` against each benchmark other than itself."""
    pairs = list(LABELLED)
    for benchmark in BENCHMARKS:
        pairs.extend((model, benchmark) for model in models if model != benchmark and (model, benchmark) not in pairs)
    return pairs


def _groups(data: pd.DataFrame):
    """The forecasts of each horizon and quantile, in order."""
    for horizon in sorted(data["horizon"].unique()):
        of_horizon = data[data["horizon"] == horizon]
        for quantile in sorted(of_horizon["quantile"].unique()):
            yield int(horizon), float(quantile), of_horizon[of_horizon["quantile"] == quantile]


def scorecard(forecasts_with_outcomes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The scorecard and the test-size table.

    The scorecard has one row per horizon, quantile, model, benchmark and sample, with the output of `compare`:
    for the comparisons of `LABELLED` and for each model against `stress`, `own_history` and `unconditional`.
    `sample` is `full`, `ex_2020_21` (without the forecasts whose window touches 2020Q1 to 2021Q4) or
    `ex_2008_13` (without those whose window touches 2008Q1 to 2013Q4). `label` is filled only for the
    comparisons of `LABELLED` at `LABEL_QUANTILE`, in the row of the full sample; every other row is numbers.

    The test-size table has one row per labelled comparison: the dimensions given to `simulate_size` (the origins
    of the full sample, the horizon, and the median number of countries, rounded down), `SIZE_REPS` and
    `SIZE_SEED`, what it returned, and the rule `passes` applied: `p < 0.10`, `statistic < critical_value`, or
    `no test` when the comparison has fewer than 30 origins or no country, so that nothing is simulated.
    """
    data = forecasts_with_outcomes
    models = list(pd.unique(data["model"]))
    rows, size_rows = [], []
    for horizon, quantile, group in _groups(data):
        by_sample = {sample: group[_in_sample(group, sample)] for sample in SAMPLES}
        for model, benchmark in _pairs(models):
            results = {
                sample: compare(origin_losses(by_sample[sample], model, benchmark, quantile), horizon)
                for sample in SAMPLES
            }
            label = np.nan
            if (model, benchmark) in LABELLED and np.isclose(quantile, LABEL_QUANTILE):
                full = results["full"]
                n_countries = int(full["n_countries"]) if full["n_origins"] else 0  # the median, rounded down
                rate, critical = simulate_size(full["n_origins"], horizon, n_countries)
                label = verdict(
                    passes(full["statistic"], full["p"], rate, critical),
                    full["skill"],
                    results["ex_2020_21"]["skill"],
                    results["ex_2008_13"]["skill"],
                )
                size_rows.append(
                    {
                        "horizon": horizon,
                        "quantile": quantile,
                        "model": model,
                        "benchmark": benchmark,
                        "n_origins": full["n_origins"],
                        "n_countries": n_countries,
                        "reps": SIZE_REPS,
                        "seed": SIZE_SEED,
                        "rejection_rate": rate,
                        "critical_value": critical,
                        "rule": RULE_NONE if np.isnan(rate) else RULE_P if rate <= SIZE_LIMIT else RULE_CRITICAL,
                    }
                )
            for sample in SAMPLES:
                rows.append(
                    {
                        "horizon": horizon,
                        "quantile": quantile,
                        "model": model,
                        "benchmark": benchmark,
                        "sample": sample,
                        **results[sample],
                        "label": label if sample == "full" else np.nan,
                    }
                )
    card = pd.DataFrame(rows, columns=SCORECARD_COLUMNS).astype({"label": object})
    return card, pd.DataFrame(size_rows, columns=TEST_SIZE_COLUMNS)


def by_country(forecasts_with_outcomes: pd.DataFrame) -> pd.DataFrame:
    """Skill by country, in the full sample: numbers only, no test and no label.

    One row per country, horizon, quantile, model and benchmark, for the comparisons of the scorecard:
    `n_origins`, the origins at which the country has both forecasts and an outcome, and `skill`, one minus the
    ratio of the country's mean losses over them.
    """
    data = forecasts_with_outcomes
    pairs = _pairs(list(pd.unique(data["model"])))
    rows = []
    for horizon, quantile, group in _groups(data):
        for country, mine in group.groupby("country"):
            for model, benchmark in pairs:
                losses = origin_losses(mine, model, benchmark, quantile)
                rows.append(
                    {
                        "country": country,
                        "horizon": horizon,
                        "quantile": quantile,
                        "model": model,
                        "benchmark": benchmark,
                        "n_origins": len(losses),
                        "skill": _skill(losses),
                    }
                )
    return pd.DataFrame(rows, columns=BY_COUNTRY_COLUMNS)


def vintage_shares(forecasts_with_outcomes: pd.DataFrame) -> pd.DataFrame:
    """How much of each comparison is real time: the shares of its scored forecasts read from vintages.

    One row per row of the scorecard, in its order. The scored forecasts of a comparison in a sample are the
    pairs of country and origin that are in its losses: both have a forecast, the outcome is known, and the
    window is in the sample. `share_gdp_vintage` is the share of them whose GDP was read as it stood at the
    origin (`gdp_mode` is `vintage`), `share_credit_vintage` the share whose two credit ratios both were, and
    `share_vintage` the share for which GDP and both credit ratios were. The rest used the latest values with a
    publication lag, as every forecast does for a series whose source has no archive. The stress index is read
    that way in every forecast and is not counted here. NaN where a comparison has no scored forecast.
    """
    data = forecasts_with_outcomes
    pairs = _pairs(list(pd.unique(data["model"])))
    keys = ["origin", "country"]
    rows = []
    for horizon, quantile, group in _groups(data):
        scored = group.dropna(subset=["forecast", "outcome"])
        for model, benchmark in pairs:
            both = scored[scored["model"] == model].merge(
                scored.loc[scored["model"] == benchmark, keys], on=keys, validate="one_to_one"
            )
            for sample in SAMPLES:
                kept = both[_in_sample(both, sample)]
                gdp, credit = kept["gdp_mode"] == "vintage", kept["credit_mode"] == "vintage"
                shares = [float(part.mean()) if len(kept) else np.nan for part in (gdp, credit, gdp & credit)]
                rows.append(
                    {
                        "horizon": horizon,
                        "quantile": quantile,
                        "model": model,
                        "benchmark": benchmark,
                        "sample": sample,
                        **dict(zip(SHARE_COLUMNS, shares, strict=True)),
                    }
                )
    return pd.DataFrame(rows, columns=[*COMPARISON_COLUMNS, *SHARE_COLUMNS])
