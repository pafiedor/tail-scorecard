"""The walk-forward backtest: at each month end, forecast from what was known on that day.

At every origin each series is taken as it was known then (`realtime.known_at`), the features and the training
panel are rebuilt from those series alone, and every model forecasts the target's change from the last month
known to `horizon` months later. Outcomes are attached afterwards, from the latest vintage.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from tail_scorecard.realtime import known_at, latest
from tail_scorecard.us_costs import models
from tail_scorecard.us_costs.targets import features, log_change, training_panel

QUANTILES = (0.5, 0.9, 0.95)
HORIZONS = (3, 12)
FIRST_FORECAST_MONTHS = 240  # the first origin is the first month end with this many months of the target known
MIN_TARGET_MONTHS = 360  # a target with a shorter history is dropped

MODELS = models.MODELS
PREDICTORS = ("unrate", "oil", "gscpi")
# The predictors each model uses besides the target; they decide the mode of its forecasts.
PREDICTORS_USED = {
    "unconditional": (),
    "own_history": (),
    "signals": ("unrate", "oil"),
    "signals_supply": ("unrate", "oil", "gscpi"),
    "garch": (),
}

FORECAST_COLUMNS = [
    "target",
    "family",
    "horizon",
    "quantile",
    "model",
    "origin",
    "base_month",
    "outcome_month",
    "forecast",
    "reordered",
    "mode",
    "n_train",
]
NOTE_COLUMNS = ["target", "note"]


def _month_end_on_or_before(date: pd.Timestamp) -> pd.Period:
    month = pd.Timestamp(date).to_period("M")
    return month if month.end_time.normalize() <= pd.Timestamp(date) else month - 1


def _origins(vintages: pd.DataFrame, last_origin: pd.Timestamp | None) -> pd.DatetimeIndex:
    """Every month end from the target's first observation to `last_origin`.

    Without `last_origin`, the last one is the last month end the target's archive covers: the last on or before
    its newest vintage date.
    """
    last = vintages["realtime_start"].max() if last_origin is None else last_origin
    months = pd.period_range(vintages["obs_date"].min().to_period("M"), _month_end_on_or_before(last), freq="M")
    return pd.DatetimeIndex(months.end_time.normalize())


@dataclass(frozen=True)
class OriginInputs:
    """What one origin gives every model: the target as known then, the features built from it, and the modes."""

    origin: pd.Timestamp
    base_month: pd.Timestamp  # the last month of the target known at the origin
    known: pd.Series  # the target as known at the origin
    feats: pd.DataFrame  # the features, one row per month of `known`
    now: pd.Series  # the feature row of `base_month`
    monthly: pd.Series  # the target's monthly log changes
    target_mode: str
    modes: dict[str, str]  # the mode of each predictor

    def training_panel(self, horizon: int) -> pd.DataFrame:
        """The training panel for `horizon`: the months whose outcome was known at the origin."""
        return training_panel(self.known, self.feats, horizon)


def origin_inputs(
    target: str, cache: dict[str, pd.DataFrame], registry: pd.DataFrame, last_origin: pd.Timestamp | None = None
) -> Iterator[OriginInputs]:
    """The inputs of every origin of `target`, from the first with 240 months of the target known."""
    lags = registry.set_index("key")["pub_lag_months"]
    started = False
    for origin in _origins(cache[target], last_origin):
        known, target_mode = known_at(cache[target], origin, int(lags[target]))
        known = known.dropna()
        if not started and len(known) < FIRST_FORECAST_MONTHS:
            continue
        started = True
        predictors, modes = {}, {}
        for key in PREDICTORS:
            predictors[key], modes[key] = known_at(cache[key], origin, int(lags[key]))
        base_month = known.index[-1]
        feats = features(known, predictors["unrate"], predictors["oil"], predictors["gscpi"])
        yield OriginInputs(
            origin=origin,
            base_month=base_month,
            known=known,
            feats=feats,
            now=feats.loc[base_month],
            monthly=log_change(known, 1),
            target_mode=target_mode,
            modes=modes,
        )


def _target_rows(target: str, cache: dict[str, pd.DataFrame], registry: pd.DataFrame, last_origin) -> list[dict]:
    family = registry.set_index("key").loc[target, "family"]
    rows = []
    for at in origin_inputs(target, cache, registry, last_origin):
        for horizon in HORIZONS:
            train = at.training_panel(horizon)
            for name, model in MODELS.items():
                forecast, reordered = models.reorder(model(train, at.now, at.monthly, horizon, QUANTILES))
                used = [at.target_mode, *(at.modes[key] for key in PREDICTORS_USED[name])]
                for quantile in QUANTILES:
                    rows.append(
                        {
                            "target": target,
                            "family": family,
                            "horizon": horizon,
                            "quantile": quantile,
                            "model": name,
                            "origin": at.origin,
                            "base_month": at.base_month,
                            "outcome_month": at.base_month + pd.DateOffset(months=horizon),
                            "forecast": forecast[quantile],
                            "reordered": reordered,
                            "mode": "vintage" if all(mode == "vintage" for mode in used) else "lagged",
                            "n_train": len(train),
                        }
                    )
    return rows


def kept_targets(
    cache: dict[str, pd.DataFrame], registry: pd.DataFrame, targets: list[str] | None = None
) -> tuple[list[str], list[dict]]:
    """The targets the backtest forecasts, and a note on each it drops.

    `targets` defaults to the registry's targets. A target is dropped when it is not in the cache or its
    history is shorter than 360 months.
    """
    if targets is None:
        targets = list(registry.loc[registry["role"] == "target", "key"])
    kept, notes = [], []
    for target in targets:
        if target not in cache:
            notes.append({"target": target, "note": "dropped: not in the cache"})
            continue
        months = int(latest(cache[target]).notna().sum())
        if months < MIN_TARGET_MONTHS:
            note = f"dropped: {months} months of history, {MIN_TARGET_MONTHS} needed"
            notes.append({"target": target, "note": note})
            continue
        kept.append(target)
    return kept, notes


def run_backtest(
    cache: dict[str, pd.DataFrame],
    registry: pd.DataFrame,
    targets: list[str] | None = None,
    last_origin: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The forecasts, one row per target, origin, horizon, model and quantile, and the notes on dropped targets.

    `targets` defaults to the registry's targets. Origins are month ends; they stop at `last_origin`, or at the
    last month end each target's archive covers. `base_month` is the last month of the target known at the
    origin and the forecast is of the log change from it to `outcome_month`. `forecast` is the value after
    reordering; a model that cannot forecast keeps its rows, with NaN. `n_train` counts the months whose
    outcome was known at the origin. `mode` is `vintage` when the target and every predictor the model uses
    were read from their vintages at that origin, else `lagged`.
    """
    kept, notes = kept_targets(cache, registry, targets)
    rows = []
    for target in kept:
        rows.extend(_target_rows(target, cache, registry, last_origin))
    return pd.DataFrame(rows, columns=FORECAST_COLUMNS), pd.DataFrame(notes, columns=NOTE_COLUMNS)


def attach_outcomes(forecasts: pd.DataFrame, cache: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """`forecasts` with `outcome`: the log change from `base_month` to `outcome_month` in the latest vintage.

    NaN where either month is not published.
    """
    out = forecasts.copy()
    out["outcome"] = np.nan
    for target, rows in out.groupby("target"):
        logs = np.log(latest(cache[target]))
        change = logs.reindex(rows["outcome_month"]).to_numpy() - logs.reindex(rows["base_month"]).to_numpy()
        out.loc[rows.index, "outcome"] = 100 * change
    return out
