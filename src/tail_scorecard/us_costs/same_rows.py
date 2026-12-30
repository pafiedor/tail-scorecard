"""The same-rows check: the supply-chain model against benchmarks fitted on the rows it is fitted on.

`signals_supply` is fitted only on the training rows where the supply-chain index exists, while the backtest's
benchmarks are fitted on the target's whole history. Its skill in the scorecard therefore mixes the index with
a shorter, more recent estimation window. Here `own_history`, `signals` and `unconditional` are fitted again at
every origin on the training rows where the index is not missing, and `signals_supply` is scored against each.

The check reports numbers only. It applies no reading rule and gives no label.
"""

import numpy as np
import pandas as pd

from tail_scorecard.scoring import against, pinball, touches_episode
from tail_scorecard.us_costs import models
from tail_scorecard.us_costs.backtest import HORIZONS, QUANTILES, kept_targets, origin_inputs

MODEL = "signals_supply"
BENCHMARKS = ("own_history", "signals", "unconditional")
INDEX_COLUMN = "gscpi"
GROUP_COLUMNS = ["target", "family", "horizon", "quantile"]
FORECAST_COLUMNS = [*GROUP_COLUMNS, "model", "origin", "base_month", "outcome_month", "forecast", "n_rows"]
COLUMNS = [
    *GROUP_COLUMNS,
    "benchmark",
    "n_origins",
    "n_windows",
    "skill",
    "dm_p",
    "skill_ex_2021_22",
    "n_origins_ex_2021_22",
    "published_skill",
]


def same_rows_forecasts(
    cache: dict[str, pd.DataFrame],
    registry: pd.DataFrame,
    targets: list[str] | None = None,
    last_origin: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """The forecasts the check scores: one row per target, origin, horizon, model and quantile.

    The targets, the origins and everything each origin gives a model are the backtest's. `model` is
    `signals_supply`, whose forecasts are the backtest's own, or one of `BENCHMARKS`, which here means that
    model fitted on the training rows where the index is not missing: of those rows it uses the ones complete
    in its own columns, and it needs 120 of them, as in the backtest. `forecast` is the value after
    reordering, NaN where the model cannot forecast. `n_rows` counts the training rows with the index.
    """
    kept, _ = kept_targets(cache, registry, targets)
    families = registry.set_index("key")["family"]
    rows = []
    for target in kept:
        for at in origin_inputs(target, cache, registry, last_origin):
            for horizon in HORIZONS:
                train = at.training_panel(horizon)
                with_index = train[train[INDEX_COLUMN].notna()]
                for name, panel in ((MODEL, train), *((benchmark, with_index) for benchmark in BENCHMARKS)):
                    forecast, _ = models.reorder(models.MODELS[name](panel, at.now, at.monthly, horizon, QUANTILES))
                    for quantile in QUANTILES:
                        rows.append(
                            {
                                "target": target,
                                "family": families[target],
                                "horizon": horizon,
                                "quantile": quantile,
                                "model": name,
                                "origin": at.origin,
                                "base_month": at.base_month,
                                "outcome_month": at.base_month + pd.DateOffset(months=horizon),
                                "forecast": forecast[quantile],
                                "n_rows": len(with_index),
                            }
                        )
    return pd.DataFrame(rows, columns=FORECAST_COLUMNS)


def _score(rows: pd.DataFrame, benchmark: str, horizon: int, quantile: float) -> tuple[int, float, float]:
    """Origins scored, skill and Diebold-Mariano p-value of the index model against `benchmark` in `rows`."""
    scored = rows.dropna(subset=["forecast", "outcome"]).sort_values("origin")
    scored = scored.assign(loss=pinball(scored["outcome"], scored["forecast"], quantile))
    losses = scored.pivot(index="origin", columns="model", values="loss")
    if MODEL not in losses or benchmark not in losses:
        return 0, np.nan, np.nan
    both = losses[[MODEL, benchmark]].dropna()
    return len(both), *against(both, MODEL, benchmark, horizon)


def _published(scorecard: pd.DataFrame | None, keys: dict, benchmark: str) -> float:
    column = f"skill_vs_{benchmark}"
    if scorecard is None or column not in scorecard:
        return np.nan
    mine = (scorecard["model"] == MODEL) & (scorecard["sample"] == "full")
    for name in ("target", "horizon", "quantile"):
        mine &= scorecard[name] == keys[name]
    found = scorecard.loc[mine, column]
    return float(found.iloc[0]) if len(found) else np.nan


def same_rows_check(forecasts_with_outcomes: pd.DataFrame, scorecard: pd.DataFrame | None = None) -> pd.DataFrame:
    """The check: one row per target, horizon, quantile and benchmark, in numbers only.

    `forecasts_with_outcomes` are `same_rows_forecasts` with `outcome` attached. `signals_supply` is scored
    against the same-rows `benchmark` on the origins where both have a forecast and an outcome: `n_origins`
    counts them and `n_windows` is `n_origins // horizon`. `skill` is one minus the ratio of mean pinball
    losses and `dm_p` the one-sided Diebold-Mariano p-value that the loss of `signals_supply` is the lower
    one, both as in the scorecard. `skill_ex_2021_22` and `n_origins_ex_2021_22` leave out the forecasts whose
    outcome window touches 2021-01 to 2022-12. `published_skill` is, for comparison, the full-sample skill of
    `signals_supply` against the full-history benchmark of that name in `scorecard`; NaN where the scorecard
    does not report one, as for `signals`, or when no scorecard is given.
    """
    data = forecasts_with_outcomes
    outside = ~touches_episode(data)
    rows = []
    for keys, group in data.groupby(GROUP_COLUMNS, sort=False, dropna=False):
        named = dict(zip(GROUP_COLUMNS, keys, strict=True))
        horizon, quantile = int(named["horizon"]), float(named["quantile"])
        for benchmark in BENCHMARKS:
            n_origins, skill, dm_p = _score(group, benchmark, horizon, quantile)
            n_ex, skill_ex, _ = _score(group[outside.loc[group.index]], benchmark, horizon, quantile)
            rows.append(
                {
                    **named,
                    "benchmark": benchmark,
                    "n_origins": n_origins,
                    "n_windows": n_origins // horizon,
                    "skill": skill,
                    "dm_p": dm_p,
                    "skill_ex_2021_22": skill_ex,
                    "n_origins_ex_2021_22": n_ex,
                    "published_skill": _published(scorecard, named, benchmark),
                }
            )
    return pd.DataFrame(rows, columns=COLUMNS)
