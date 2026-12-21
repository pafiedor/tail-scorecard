"""A synthetic cache and its registry: no network, no real series, every number made up.

`make_cache` returns frames in exactly the cache format (`obs_date`, `value`, `realtime_start`,
`realtime_end`). Every observation has two vintages: a first print on the 15th of the month after the
observation, and a revision on the 15th of the month after that, current ever since.
"""

import numpy as np
import pandas as pd

from tail_scorecard.registry import COLUMNS as REGISTRY_COLUMNS
from tail_scorecard.sources import COLUMNS, OPEN_END

START = pd.Timestamp("1990-01-01")
TARGETS = ("target_a", "target_b")
PUB_LAG_MONTHS = 1


def make_registry() -> pd.DataFrame:
    """The registry that matches `make_cache`: two targets, one per family, and the three predictors."""
    rows = [
        ("target_a", "property", "target", "Synthetic target A"),
        ("target_b", "casualty", "target", "Synthetic target B"),
        ("unrate", "", "predictor", "Synthetic unemployment rate"),
        ("oil", "", "predictor", "Synthetic oil price"),
        ("gscpi", "", "predictor", "Synthetic supply-chain index"),
    ]
    registry = pd.DataFrame(rows, columns=["key", "family", "role", "description"])
    registry["source"] = "synthetic"
    registry["code"] = ""
    registry["title_must_contain"] = ""
    registry["pub_lag_months"] = PUB_LAG_MONTHS
    return registry[REGISTRY_COLUMNS]


def _ar1(rng, months: int, mean: float, persistence: float, scale: float) -> np.ndarray:
    values = np.empty(months)
    level = mean
    for i in range(months):
        level = mean + persistence * (level - mean) + scale * rng.standard_normal()
        values[i] = level
    return values


def _two_vintages(final: np.ndarray, first: np.ndarray) -> pd.DataFrame:
    """`first` current from the 15th of the next month until the day before `final` replaces it a month on."""
    obs = pd.date_range(START, periods=len(final), freq="MS")
    months = obs.to_period("M")
    first_print = (months + 1).to_timestamp() + np.timedelta64(14, "D")
    revision = (months + 2).to_timestamp() + np.timedelta64(14, "D")
    frame = pd.DataFrame(
        {
            "obs_date": [*obs, *obs],
            "value": [*first, *final],
            "realtime_start": [*first_print, *revision],
            "realtime_end": [*(revision - np.timedelta64(1, "D")), *([OPEN_END] * len(obs))],
        }
    )[COLUMNS]
    frame["value"] = frame["value"].astype(float)
    for column in ("obs_date", "realtime_start", "realtime_end"):
        frame[column] = frame[column].astype("datetime64[ns]")
    return frame


def make_cache(months: int = 420, seed: int = 0) -> dict[str, pd.DataFrame]:
    """A full cache of `months` monthly observations from `START`, keyed as `make_registry` names them."""
    rng = np.random.default_rng(seed)
    unrate = np.clip(_ar1(rng, months, 5.5, 0.97, 0.2), 2.0, None)
    oil = 40 * np.exp(np.cumsum(0.06 * rng.standard_normal(months)))
    gscpi = _ar1(rng, months, 0.0, 0.9, 0.4)
    oil12 = np.zeros(months)
    oil12[12:] = 100 * np.log(oil[12:] / oil[:-12])

    cache = {}
    for key, loading in zip(TARGETS, (0.010, 0.004), strict=True):
        drift = 0.25 + loading * oil12 + 0.10 * gscpi - 0.03 * (unrate - 5.5)
        change = np.empty(months)
        previous = 0.25
        for i in range(months):
            previous = drift[i] + 0.3 * (previous - 0.25) + 0.3 * rng.standard_normal()
            change[i] = previous
        level = 100 * np.exp(np.cumsum(change) / 100)
        cache[key] = _two_vintages(level, level * np.exp(0.001 * rng.standard_normal(months)))
    cache["unrate"] = _two_vintages(unrate, unrate + 0.1 * np.round(rng.standard_normal(months)))
    cache["oil"] = _two_vintages(oil, oil * np.exp(0.002 * rng.standard_normal(months)))
    cache["gscpi"] = _two_vintages(gscpi, gscpi + 0.05 * rng.standard_normal(months))
    return cache


def vintages_from(frame: pd.DataFrame, date: pd.Timestamp) -> pd.DataFrame:
    """`frame` as an archive that only starts on `date`: what was current then, first seen then, and all later."""
    kept = frame[frame["realtime_end"] >= date].copy()
    kept["realtime_start"] = kept["realtime_start"].clip(lower=date)
    return kept.reset_index(drop=True)


def make_level_shift_cache(months: int = 432, shift_at: int = 240, seed: int = 0) -> dict[str, pd.DataFrame]:
    """One target, `target_a`, whose inflation steps down at month `shift_at`, and an index that starts there.

    The target's log level is a trend plus noise around it; the trend rises 0.6 a month before the step and
    0.1 a month from it on, and nothing else moves the target. The index is noise that has nothing to do with
    the target, and it has no value before the step. So a model fitted only where the index exists is fitted
    on the months after the step, and that alone sets it apart from one fitted on the whole history.
    """
    rng = np.random.default_rng(seed)
    unrate = np.clip(_ar1(rng, months, 5.5, 0.97, 0.2), 2.0, None)
    oil = 40 * np.exp(np.cumsum(0.06 * rng.standard_normal(months)))
    index = rng.standard_normal(months)
    trend = np.cumsum(np.where(np.arange(months) < shift_at, 0.6, 0.1))
    level = 100 * np.exp((trend + 1.5 * rng.standard_normal(months)) / 100)
    gscpi = _two_vintages(index, index)
    gscpi = gscpi[gscpi["obs_date"] >= START + pd.DateOffset(months=shift_at)].reset_index(drop=True)
    return {
        "target_a": _two_vintages(level, level),
        "unrate": _two_vintages(unrate, unrate),
        "oil": _two_vintages(oil, oil),
        "gscpi": gscpi,
    }
