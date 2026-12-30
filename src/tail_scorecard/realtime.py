"""What was known about a series on a given date.

A vintage frame has one row per published value: `obs_date`, `value`, and the real-time range
`realtime_start`..`realtime_end` (inclusive at both ends) during which that value was current. A value published
as missing is NaN and stays NaN; nothing is filled.
"""

import pandas as pd


def _by_obs_date(rows: pd.DataFrame) -> pd.Series:
    series = rows.set_index("obs_date")["value"].astype(float).sort_index()
    series.index.name = "obs_date"
    return series


def latest(vintages: pd.DataFrame) -> pd.Series:
    """The current value of every observation: the one from its most recent vintage."""
    rows = vintages.sort_values("realtime_start").drop_duplicates("obs_date", keep="last")
    return _by_obs_date(rows)


def known_at(vintages: pd.DataFrame, origin: pd.Timestamp, pub_lag_months: int) -> tuple[pd.Series, str]:
    """The series as known on `origin`, and the mode used: `"vintage"` or `"lagged"`.

    `vintage`: `origin` is on or after the earliest vintage. Each observation takes the value whose real-time range
    contains `origin`; observations first published after `origin` are absent.

    `lagged`: `origin` is earlier than any vintage. The latest values, restricted to observations dated no later
    than `origin`'s month minus `pub_lag_months`.
    """
    origin = pd.Timestamp(origin)
    if origin >= vintages["realtime_start"].min():
        current = (vintages["realtime_start"] <= origin) & (vintages["realtime_end"] >= origin)
        return _by_obs_date(vintages[current]), "vintage"
    return lagged(vintages, origin, pub_lag_months), "lagged"


def lagged(vintages: pd.DataFrame, origin: pd.Timestamp, pub_lag_months: int) -> pd.Series:
    """The latest values, restricted to observations dated no later than `origin`'s month minus `pub_lag_months`.

    Whatever the vintages cover: for a series with no archive, whose one vintage is the day it was fetched.
    """
    cutoff = (pd.Timestamp(origin).to_period("M") - pub_lag_months).to_timestamp()
    values = latest(vintages)
    return values[values.index <= cutoff]
