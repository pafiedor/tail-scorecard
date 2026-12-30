"""Features of the country panel: growth, stress and credit changes by quarter, and the training rows.

Every series is indexed by the first day of its quarter (stress by the first day of its month). Each is first put
on a complete range, so a missing quarter gives NaN rather than a change over the wrong span. The features
`stress`, `bank8` and `total8` are carried forward at most `MAX_CARRY_QUARTERS`; nothing else is filled.
"""

import numpy as np
import pandas as pd

FEATURE_COLUMNS = ["growth4", "growth1", "stress", "bank8", "total8"]
MAX_CARRY_QUARTERS = 2
CREDIT_CHANGE_QUARTERS = 8


def _complete(series: pd.Series, freq: str) -> pd.Series:
    """`series` on every period from its first to its last."""
    if series.empty:
        return series.astype(float)
    periods = pd.date_range(series.index.min(), series.index.max(), freq=freq, name=series.index.name)
    return series.astype(float).reindex(periods)


def growth(gdp: pd.Series, quarters: int) -> pd.Series:
    """`(400 / quarters) * (ln Y[q] - ln Y[q - quarters])`, indexed by `q`; NaN where either value is missing."""
    logs = np.log(_complete(gdp, "QS"))
    return (400 / quarters) * (logs - logs.shift(quarters))


def quarterly_mean(monthly: pd.Series) -> pd.Series:
    """The mean of each quarter's three months, by quarter start; NaN unless all three are present."""
    by_quarter = monthly.astype(float).groupby(monthly.index.to_period("Q").to_timestamp())
    return _complete(by_quarter.mean().where(by_quarter.count() == 3), "QS")


def _carried(feature: pd.Series, quarters: pd.DatetimeIndex) -> pd.Series:
    """`feature` on `quarters`, each gap taking the last value before it, at most `MAX_CARRY_QUARTERS` back."""
    either = feature.index.union(quarters)
    every = pd.date_range(either.min(), either.max(), freq="QS")
    return feature.reindex(every).ffill(limit=MAX_CARRY_QUARTERS).reindex(quarters)


def credit_change(ratio: pd.Series) -> pd.Series:
    """The change of a credit ratio over `CREDIT_CHANGE_QUARTERS`, in points, by quarter; nothing is carried."""
    level = _complete(ratio, "QS")
    return level - level.shift(CREDIT_CHANGE_QUARTERS)


def features(gdp: pd.Series, stress_monthly: pd.Series, bank_ratio: pd.Series, total_ratio: pd.Series) -> pd.DataFrame:
    """One row per quarter of the range of `gdp`, with `FEATURE_COLUMNS`; NaN where a feature is not known."""
    quarters = _complete(gdp, "QS").index
    if quarters.empty:
        return pd.DataFrame(index=quarters, columns=FEATURE_COLUMNS, dtype=float)

    return pd.DataFrame(
        {
            "growth4": growth(gdp, 4),
            "growth1": growth(gdp, 1),
            "stress": _carried(quarterly_mean(stress_monthly), quarters),
            "bank8": _carried(credit_change(bank_ratio), quarters),
            "total8": _carried(credit_change(total_ratio), quarters),
        },
        index=quarters,
    )[FEATURE_COLUMNS]


def training_rows(gdp: pd.Series, feats: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """The features plus `y`, average annualised growth from `q` to `q + horizon`, for each `q` with a `y`.

    A row missing a feature keeps NaN in that column.
    """
    y = growth(gdp, horizon).shift(-horizon).dropna()
    rows = feats.reindex(y.index)
    rows["y"] = y
    return rows


def same_rows(panels: dict[str, pd.DataFrame], min_rows: int = 60) -> pd.DataFrame:
    """The countries' training rows stacked, with a `country` column, indexed by quarter.

    Only rows where every feature and `y` are present are kept, and only countries with at least `min_rows` of them.
    """
    columns = [*FEATURE_COLUMNS, "y"]
    complete = {country: rows.dropna(subset=columns) for country, rows in panels.items()}
    kept = [rows.assign(country=country) for country, rows in complete.items() if len(rows) >= min_rows]
    if not kept:
        return pd.DataFrame(columns=["country", *columns])
    return pd.concat(kept)[["country", *columns]]
