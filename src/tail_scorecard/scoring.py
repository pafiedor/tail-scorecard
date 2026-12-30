"""Scoring: pinball loss, tests that allow for overlapping forecast windows, and the scorecard."""

import numpy as np
import pandas as pd
from statsmodels.stats.contrast import ContrastResults

BENCHMARKS = ("unconditional", "own_history")
MIN_DM_PAIRS = 30
EPISODE_FIRST = pd.Period("2021-01", freq="M")
EPISODE_LAST = pd.Period("2022-12", freq="M")
SAMPLES = ("full", "ex_2021_22")
GROUP_COLUMNS = ["target", "family", "horizon", "quantile"]
SCORECARD_COLUMNS = [
    *GROUP_COLUMNS,
    "model",
    "sample",
    "n_origins",
    "n_windows",
    "n_missing",
    "n_reordered",
    "exceedances",
    "hit_rate",
    "coverage_p",
    "pinball",
    *(f"skill_vs_{benchmark}" for benchmark in BENCHMARKS),
    *(f"dm_p_vs_{benchmark}" for benchmark in BENCHMARKS),
    "share_vintage",
]


def pinball(y, q, tau) -> np.ndarray:
    """The pinball loss of the forecast `q` of the `tau` quantile when the outcome is `y`."""
    y, q = np.asarray(y, dtype=float), np.asarray(q, dtype=float)
    return (y - q) * (tau - (y < q))


def nw_variance(x: np.ndarray, lag: int) -> float:
    """The Newey-West long-run variance of `x`: autocovariances up to `lag`, with Bartlett weights."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    d = x - x.mean()
    variance = float(d @ d) / n
    for k in range(1, min(lag, n - 1) + 1):
        variance += 2 * (1 - k / (lag + 1)) * float(d[k:] @ d[:-k]) / n
    return variance


def t_statistic(x: np.ndarray, horizon: int, null_mean: float = 0.0) -> float:
    """The mean of `x` less `null_mean`, over its standard error, for forecasts `horizon` periods ahead.

    The variance is Newey-West with lag `horizon - 1`, and the statistic carries the Harvey-Leybourne-Newbold
    small-sample correction. It is to be read against Student's t with `len(x) - 1` degrees of freedom. NaN
    when the variance estimate is not positive.
    """
    n = len(x)
    if n < 2:
        return np.nan
    variance = nw_variance(x, horizon - 1)
    if not variance > 0:
        return np.nan
    correction = (n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n
    if correction <= 0:
        return np.nan
    return float((np.mean(x) - null_mean) / np.sqrt(variance / n) * np.sqrt(correction))


_t_statistic = t_statistic  # the name it had before it was public


def _two_sided_p(statistic: float, df: int) -> float:
    """The two-sided p-value of `statistic` against Student's t with `df` degrees of freedom."""
    return float(ContrastResults(t=statistic, df_denom=df).pvalue)


def dm_test(loss_model, loss_bench, horizon: int) -> float:
    """The one-sided Diebold-Mariano p-value that the model's mean loss is lower than the benchmark's.

    A small value favours the model. NaN under 30 pairs, or when the variance estimate is not positive.
    """
    difference = np.asarray(loss_model, dtype=float) - np.asarray(loss_bench, dtype=float)
    if len(difference) < MIN_DM_PAIRS:
        return np.nan
    statistic = t_statistic(difference, horizon)
    if np.isnan(statistic):
        return np.nan
    tail = _two_sided_p(statistic, len(difference) - 1) / 2
    return tail if statistic <= 0 else 1 - tail


def coverage_test(y, q, tau, horizon) -> tuple[float, float]:
    """The share of outcomes `y` above the forecasts `q`, and the two-sided p-value against `1 - tau`.

    The p-value uses the same variance, correction and distribution as `dm_test`; it is NaN when the variance
    estimate is not positive, as when no outcome or every outcome is above its forecast.
    """
    hits = (np.asarray(y, dtype=float) > np.asarray(q, dtype=float)).astype(float)
    if len(hits) == 0:
        return np.nan, np.nan
    hit_rate = float(hits.mean())
    statistic = t_statistic(hits, horizon, 1 - tau)
    if np.isnan(statistic):
        return hit_rate, np.nan
    return hit_rate, _two_sided_p(statistic, len(hits) - 1)


def touches(
    first: pd.PeriodIndex, last: pd.PeriodIndex, episode_first: pd.Period, episode_last: pd.Period
) -> np.ndarray:
    """Whether each run of periods from `first` to `last`, both included, overlaps the episode, ends included."""
    return np.asarray((first <= episode_last) & (last >= episode_first))


def touches_episode(rows: pd.DataFrame) -> pd.Series:
    """Whether the months after `base_month` up to and including `outcome_month` touch 2021-01 to 2022-12."""
    first = pd.PeriodIndex(rows["base_month"], freq="M") + 1
    last = pd.PeriodIndex(rows["outcome_month"], freq="M")
    return pd.Series(touches(first, last, EPISODE_FIRST, EPISODE_LAST), index=rows.index)


def against(losses: pd.DataFrame, model: str, benchmark: str, horizon: int) -> tuple[float, float]:
    """Skill and Diebold-Mariano p-value of `model` against `benchmark`, on the origins both were scored at."""
    if model == benchmark or benchmark not in losses or model not in losses:
        return np.nan, np.nan
    common = losses[[model, benchmark]].dropna()
    if common.empty:
        return np.nan, np.nan
    loss_model, loss_bench = common[model].to_numpy(), common[benchmark].to_numpy()
    skill = 1 - loss_model.mean() / loss_bench.mean() if loss_bench.mean() != 0 else np.nan
    return skill, dm_test(loss_model, loss_bench, horizon)


def _score_group(group: pd.DataFrame, horizon: int, quantile: float) -> list[dict]:
    """One row per model for the forecasts of one target, horizon and quantile in one sample."""
    scored = group.dropna(subset=["forecast", "outcome"]).sort_values("origin")
    scored = scored.assign(loss=pinball(scored["outcome"], scored["forecast"], quantile))
    losses = scored.pivot(index="origin", columns="model", values="loss")
    rows = []
    for model, all_rows in group.groupby("model", sort=False):
        mine = scored[scored["model"] == model]
        hit_rate, coverage_p = coverage_test(mine["outcome"], mine["forecast"], quantile, horizon)
        row = {
            "model": model,
            "n_origins": len(mine),
            "n_windows": len(mine) // horizon,
            "n_missing": int(all_rows["forecast"].isna().sum()),
            "n_reordered": int(mine["reordered"].sum()),
            "exceedances": int((mine["outcome"] > mine["forecast"]).sum()),
            "hit_rate": hit_rate,
            "coverage_p": coverage_p,
            "pinball": mine["loss"].mean() if len(mine) else np.nan,
            "share_vintage": (mine["mode"] == "vintage").mean() if len(mine) else np.nan,
        }
        for benchmark in BENCHMARKS:
            row[f"skill_vs_{benchmark}"], row[f"dm_p_vs_{benchmark}"] = against(losses, model, benchmark, horizon)
        rows.append(row)
    return rows


def scorecard(forecasts_with_outcomes: pd.DataFrame) -> pd.DataFrame:
    """The scorecard: one row per target, horizon, quantile, model and sample.

    `sample` is `full`, or `ex_2021_22`, which leaves out the forecasts whose outcome window touches 2021-01 to
    2022-12. A row is scored when it has a forecast and an outcome: `n_origins` counts those, `n_windows` is
    `n_origins // horizon`, the windows that do not overlap, and `n_reordered`, `exceedances` (outcomes above
    the forecast), `hit_rate`, `coverage_p`, `pinball` (the mean loss) and `share_vintage` describe them.
    `n_missing` counts every forecast the model could not make, with an outcome or not. Skill is one minus the
    ratio of mean losses, and it and the Diebold-Mariano p-value use the origins where the model and the
    benchmark were both scored; both are NaN for a benchmark against itself.
    """
    data = forecasts_with_outcomes
    in_sample = {"full": pd.Series(True, index=data.index), "ex_2021_22": ~touches_episode(data)}
    rows = []
    for keys, group in data.groupby(GROUP_COLUMNS, sort=False, dropna=False):
        horizon, quantile = int(keys[2]), float(keys[3])
        for sample in SAMPLES:
            for row in _score_group(group[in_sample[sample].loc[group.index]], horizon, quantile):
                rows.append({**dict(zip(GROUP_COLUMNS, keys, strict=True)), "sample": sample, **row})
    return pd.DataFrame(rows, columns=SCORECARD_COLUMNS)
