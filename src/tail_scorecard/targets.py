"""Targets and features: log changes, the monthly feature frame, and the training panel.

Every series is indexed by month-start timestamps. Each is first put on a complete monthly range, so a missing
month gives NaN rather than a change over the wrong span. Predictor levels are carried forward at most
`MAX_CARRY_MONTHS`; nothing else is filled.
"""

import numpy as np
import pandas as pd

MAX_CARRY_MONTHS = 2
FEATURE_COLUMNS = ["infl12", "infl3", "unrate", "oil12", "gscpi"]


def _monthly(series: pd.Series, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None) -> pd.Series:
    """`series` on every month from `start` (default: its first) to `end` (default: its last)."""
    start = series.index.min() if start is None else start
    end = series.index.max() if end is None else end
    months = pd.date_range(start, end, freq="MS", name=series.index.name)
    return series.astype(float).reindex(months)


def log_change(index: pd.Series, months: int) -> pd.Series:
    """`100 * (ln P[m] - ln P[m - months])`, indexed by `m`; NaN where either value is missing."""
    logs = np.log(_monthly(index))
    return 100 * (logs - logs.shift(months))


def _carried(level: pd.Series | None, months: pd.DatetimeIndex) -> pd.Series:
    """The last value known at each month, carried forward at most `MAX_CARRY_MONTHS`, on `months`.

    A series that is absent, empty or all NaN gives NaN at every month.
    """
    if level is None or level.isna().all():
        return pd.Series(np.nan, index=months)
    start = min(level.index.min(), months.min())
    end = max(level.index.max(), months.max())
    return _monthly(level, start, end).ffill(limit=MAX_CARRY_MONTHS).reindex(months)


def features(target: pd.Series, unrate: pd.Series, oil: pd.Series, gscpi: pd.Series | None) -> pd.DataFrame:
    """One row per month of the target's range: `infl12`, `infl3`, `unrate`, `oil12`, `gscpi`."""
    months = _monthly(target).index
    if oil.isna().all():
        oil12 = pd.Series(np.nan, index=months)
    else:
        start = min(oil.index.min(), months.min())
        end = max(oil.index.max(), months.max())
        oil12 = log_change(_carried(oil, pd.date_range(start, end, freq="MS")), 12).reindex(months)
    return pd.DataFrame(
        {
            "infl12": log_change(target, 12),
            "infl3": log_change(target, 3) * 4,
            "unrate": _carried(unrate, months),
            "oil12": oil12,
            "gscpi": _carried(gscpi, months),
        },
        index=months,
    )[FEATURE_COLUMNS]


def training_panel(target: pd.Series, feats: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """The feature columns plus `y`, the target's log change from `m` to `m + horizon`, for each `m` with a `y`.

    A row missing a feature keeps NaN in that column; nothing is filled.
    """
    y = log_change(target, horizon).shift(-horizon).dropna()
    panel = feats.reindex(y.index)
    panel["y"] = y
    return panel
