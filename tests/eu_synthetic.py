"""A synthetic country panel for the second application: no network, no real series, every number made up.

`make_cache` returns frames in exactly the cache format (`obs_date`, `value`, `realtime_start`, `realtime_end`),
keyed as `make_registry` names them. All releases are on the 15th.

- GDP, quarterly, two vintages per observation: a first release `GDP_LAG` months after the quarter's first month,
  and a revision when the next quarter is released. Two thirds of the way through the sample the accounts are
  rebased: on that date every quarter released before gets its revision, on the new base. So the values current on
  any one date share a base, and levels from before and after that date differ by the factor `REBASING`.
- Credit ratios, quarterly, released `CREDIT_LAG` months after the quarter's first month and never revised.
- Stress, monthly, one vintage dated after the sample, from a source with no archive (`ecb`).

Growth has a downside that widens with the stress index and with the 8-quarter change in total credit.
"""

from statistics import NormalDist

import numpy as np
import pandas as pd

from tail_scorecard.sources import COLUMNS, OPEN_END

START = pd.Timestamp("1980-01-01")
GDP_LAG = 4
CREDIT_LAG = 7
STRESS_LAG = 1
REBASING = 1.1
EXTRA_COUNTRIES = 2
ROLES = ("gdp", "bank", "total", "stress")
REGISTRY_COLUMNS = [
    "key",
    "country",
    "role",
    "panel",
    "source",
    "code",
    "title_must_contain",
    "units_must_contain",
    "frequency",
    "seasonal_adjustment_must_contain",
    "max_age_months",
    "pub_lag_months",
]


def _names(countries: int) -> list[str]:
    return [f"c{i:02d}" for i in range(1, countries + 1)]


def make_registry(countries: int = 12) -> pd.DataFrame:
    """The registry that matches `make_cache`: four series per country, the last two countries `extra`."""
    lags = {"gdp": GDP_LAG, "bank": CREDIT_LAG, "total": CREDIT_LAG, "stress": STRESS_LAG}
    names = _names(countries)
    rows = [
        {
            "key": f"{role}_{country}",
            "country": country,
            "role": role,
            "panel": "extra" if country in names[-EXTRA_COUNTRIES:] else "main",
            "source": "ecb" if role == "stress" else "synthetic",
            "frequency": "Monthly" if role == "stress" else "Quarterly",
            "pub_lag_months": lags[role],
        }
        for country in names
        for role in ROLES
    ]
    return pd.DataFrame(rows).reindex(columns=REGISTRY_COLUMNS).fillna("")


def _frame(obs, value, start, end) -> pd.DataFrame:
    frame = pd.DataFrame({"obs_date": obs, "value": value, "realtime_start": start, "realtime_end": end})[COLUMNS]
    frame["value"] = frame["value"].astype(float)
    for column in ("obs_date", "realtime_start", "realtime_end"):
        frame[column] = frame[column].astype("datetime64[ns]")
    return frame


def _released(obs: pd.DatetimeIndex, lag: int) -> pd.DatetimeIndex:
    """The 15th of the month `lag` months after each observation's first month."""
    return (obs.to_period("M") + lag).to_timestamp() + np.timedelta64(14, "D")


def _gdp_frame(obs: pd.DatetimeIndex, final: np.ndarray, noise: np.ndarray) -> pd.DataFrame:
    first_release = _released(obs, GDP_LAG)
    rebased_from = 2 * len(obs) // 3
    first = final * np.exp(noise) / np.where(np.arange(len(obs)) < rebased_from, REBASING, 1.0)
    revision = _released(obs, GDP_LAG + 3)
    revision = revision.where(revision > first_release[rebased_from], first_release[rebased_from])
    return _frame(
        [*obs, *obs],
        [*first, *final],
        [*first_release, *revision],
        [*(revision - np.timedelta64(1, "D")), *([OPEN_END] * len(obs))],
    )


def _ar1(rng, periods: int, persistence: float) -> np.ndarray:
    """An autoregression with mean zero and a stationary standard deviation of one."""
    values = np.empty(periods)
    value = rng.standard_normal()
    for i in range(periods):
        value = persistence * value + np.sqrt(1 - persistence**2) * rng.standard_normal()
        values[i] = value
    return values


def _credit_cycle(rng, quarters: int, mean: float, scale: float) -> np.ndarray:
    """A ratio whose changes are persistent and which is pulled slowly back to `mean`."""
    values = np.empty(quarters)
    level, change = mean, 0.0
    for i in range(quarters):
        change = 0.85 * change - 0.02 * (level - mean) + scale * rng.standard_normal()
        level += change
        values[i] = level
    return values


def make_cache(countries: int = 12, quarters: int = 180, seed: int = 0) -> dict[str, pd.DataFrame]:
    """A full cache of `quarters` quarterly observations from `START` for `countries` countries."""
    rng = np.random.default_rng(seed)
    obs = pd.date_range(START, periods=quarters, freq="QS")
    months = pd.date_range(START, periods=3 * quarters, freq="MS")
    after_sample = months[-1] + pd.DateOffset(years=2)
    common_stress = _ar1(rng, 3 * quarters, 0.95)
    common_shock = rng.standard_normal(quarters)

    cache = {}
    for country in _names(countries):
        stress = 0.7 * common_stress + 0.7 * _ar1(rng, 3 * quarters, 0.95)
        bank = _credit_cycle(rng, quarters, 90.0, 0.5)
        total = bank + _credit_cycle(rng, quarters, 60.0, 0.4)
        total8 = np.zeros(quarters)
        total8[8:] = total[8:] - total[:-8]
        fragility = np.clip(0.15 * total8 + stress.reshape(quarters, 3).mean(axis=1), 0, None)
        shock = 0.5 * common_shock + 0.5 * rng.standard_normal(quarters)
        downside = np.abs(rng.standard_normal(quarters))
        trend = rng.uniform(0.3, 0.8)
        growth = np.empty(quarters)
        growth[0] = trend
        for i in range(1, quarters):
            growth[i] = trend + 0.3 * (growth[i - 1] - trend) + 0.5 * shock[i] - 0.5 * fragility[i - 1] * downside[i]
        level = 100 * np.exp(np.cumsum(growth) / 100)
        cache[f"gdp_{country}"] = _gdp_frame(obs, level, 0.001 * rng.standard_normal(quarters))
        for role, ratio in (("bank", bank), ("total", total)):
            cache[f"{role}_{country}"] = _frame(obs, ratio, _released(obs, CREDIT_LAG), OPEN_END)
        cache[f"stress_{country}"] = _frame(months, 0.2 + 0.05 * stress, after_sample, OPEN_END)
    return cache


HORIZONS = (4, 12)
QUANTILES = (0.10, 0.25, 0.50)
# The standard deviation of each model's forecast error: the smaller, the lower its loss.
FORECAST_NOISE = {
    "unconditional": 1.2,
    "own_history": 1.0,
    "stress": 0.8,
    "bank_credit": 0.5,
    "total_credit": 0.1,
    "garch": 0.9,
}


def make_forecasts(countries=12, origins=100, horizons=HORIZONS, noise=None, seed=0) -> pd.DataFrame:
    """Forecasts with outcomes in the backtest's format, from 2000Q1: every number made up.

    The origin of a row is a quarter end, its base quarter the quarter before, so the window of a forecast
    `horizon` quarters ahead is the origin's quarter and the `horizon - 1` after it. Outcomes are standard normal;
    a model's forecast is the true quantile plus its own error.
    """
    noise = FORECAST_NOISE if noise is None else noise
    rng = np.random.default_rng(seed)
    quarters = pd.period_range("2000Q1", periods=origins, freq="Q")
    rows = []
    for horizon in horizons:
        for quarter in quarters:
            for country in [f"c{i:02d}" for i in range(1, countries + 1)]:
                outcome = rng.standard_normal()
                for model, sd in noise.items():
                    error = sd * rng.standard_normal()
                    for quantile in QUANTILES:
                        rows.append(
                            {
                                "country": country,
                                "horizon": horizon,
                                "quantile": quantile,
                                "model": model,
                                "origin": quarter.end_time.normalize(),
                                "base_quarter": (quarter - 1).to_timestamp(),
                                "outcome_quarter": (quarter - 1 + horizon).to_timestamp(),
                                "forecast": NormalDist().inv_cdf(quantile) + error,
                                "outcome": outcome,
                            }
                        )
    return pd.DataFrame(rows)
