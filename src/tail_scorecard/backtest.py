"""The walk-forward backtest: at each month end, forecast from what was known on that day.

At every origin each series is taken as it was known then (`realtime.known_at`), the features and the training
panel are rebuilt from those series alone, and every model forecasts the target's change from the last month
known to `horizon` months later. Outcomes are attached afterwards, from the latest vintage.
"""

import numpy as np
import pandas as pd

from tail_scorecard import models
from tail_scorecard.realtime import known_at, latest
from tail_scorecard.targets import features, log_change, training_panel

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


def _target_rows(target: str, cache: dict[str, pd.DataFrame], registry: pd.DataFrame, last_origin) -> list[dict]:
    lags = registry.set_index("key")["pub_lag_months"]
    family = registry.set_index("key").loc[target, "family"]
    rows = []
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
        now = feats.loc[base_month]
        monthly = log_change(known, 1)
        for horizon in HORIZONS:
            train = training_panel(known, feats, horizon)
            for name, model in MODELS.items():
                forecast, reordered = models.reorder(model(train, now, monthly, horizon, QUANTILES))
                used = [target_mode, *(modes[key] for key in PREDICTORS_USED[name])]
                for quantile in QUANTILES:
                    rows.append(
                        {
                            "target": target,
                            "family": family,
                            "horizon": horizon,
                            "quantile": quantile,
                            "model": name,
                            "origin": origin,
                            "base_month": base_month,
                            "outcome_month": base_month + pd.DateOffset(months=horizon),
                            "forecast": forecast[quantile],
                            "reordered": reordered,
                            "mode": "vintage" if all(mode == "vintage" for mode in used) else "lagged",
                            "n_train": len(train),
                        }
                    )
    return rows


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
    if targets is None:
        targets = list(registry.loc[registry["role"] == "target", "key"])
    rows, notes = [], []
    for target in targets:
        if target not in cache:
            notes.append({"target": target, "note": "dropped: not in the cache"})
            continue
        months = int(latest(cache[target]).notna().sum())
        if months < MIN_TARGET_MONTHS:
            note = f"dropped: {months} months of history, {MIN_TARGET_MONTHS} needed"
            notes.append({"target": target, "note": note})
            continue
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
