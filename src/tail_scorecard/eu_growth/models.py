"""The models of the country panel: four pooled quantile regressions, each country's own past, and GARCH.

A panel model takes the training rows (the output of `features.same_rows`), the feature rows of the forecast
quarter (one per country, indexed by `country`) and the quantiles. It returns one row per country of the forecast
quarter and one column per quantile. A country that is not in the training rows, or that lacks a feature the model
needs, gets a row of NaN; so does every country when the fit fails. A model never raises for those reasons. The
rules for a fit are those of the first application (`us_costs.models`): an estimate at statsmodels' iteration
limit is used, linearly dependent columns and non-finite forecasts give NaN.

The models use exactly the training rows they are given: choosing the rows is the caller's job. Forecasts that
cross are reordered, country by country.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from tail_scorecard.us_costs import models as us_models
from tail_scorecard.us_costs.models import Forecast, quantile_coefficients, reorder

GARCH_MIN_ROWS = 60

PanelModel = Callable[[pd.DataFrame, pd.DataFrame, tuple[float, ...]], pd.DataFrame]


def _table(forecasts: dict[str, Forecast], countries: pd.Index, quantiles: tuple[float, ...]) -> pd.DataFrame:
    """One row per country of `countries`: its reordered forecasts, NaN if it has none or one is not finite."""
    table = pd.DataFrame(np.nan, index=countries, columns=list(quantiles), dtype=float)
    for country, forecast in forecasts.items():
        if np.isfinite(list(forecast.values())).all():
            ordered, _ = reorder(forecast)
            table.loc[country] = [ordered[q] for q in quantiles]
    return table


def unconditional(train: pd.DataFrame, now: pd.DataFrame, quantiles: tuple[float, ...]) -> pd.DataFrame:
    """Each country's own quantiles of `y` in the training rows, whatever the features say."""
    forecasts = {}
    for country, y in train.groupby("country", sort=False)["y"]:
        if country in now.index:
            forecasts[country] = dict(zip(quantiles, np.quantile(y.to_numpy(dtype=float), quantiles), strict=True))
    return _table(forecasts, now.index, quantiles)


def pooled(columns: tuple[str, ...]) -> PanelModel:
    """A model that regresses `y` on one dummy per country and `columns`, with no constant, a quantile at a time."""
    names = list(columns)

    def model(train: pd.DataFrame, now: pd.DataFrame, quantiles: tuple[float, ...]) -> pd.DataFrame:
        codes, countries = pd.factorize(train["country"])
        y = train["y"].to_numpy(dtype=float)
        exog = np.column_stack([np.eye(len(countries))[codes], train[names].to_numpy(dtype=float)])
        if not len(y) or not (np.isfinite(y).all() and np.isfinite(exog).all()):
            return _table({}, now.index, quantiles)
        params = quantile_coefficients(y, exog, quantiles)
        if params is None:
            return _table({}, now.index, quantiles)
        effect = {country: position for position, country in enumerate(countries)}
        forecasts = {}
        for country, at in zip(now.index, now[names].to_numpy(dtype=float), strict=True):
            if country in effect and np.isfinite(at).all():
                forecasts[country] = {
                    q: float(beta[effect[country]] + at @ beta[len(countries) :])
                    for q, beta in zip(quantiles, params, strict=True)
                }
        return _table(forecasts, now.index, quantiles)

    return model


def garch(
    growth1: dict[str, pd.Series], first_quarter: dict[str, pd.Timestamp], horizon: int, quantiles: tuple[float, ...]
) -> pd.DataFrame:
    """The GARCH model of the first application on each country's quarterly growth, as average annualised growth.

    `growth1` is annualised, so a quarter of it is the quarterly change in per cent. The model is fitted on those
    changes from the country's first training quarter (`first_quarter`) and simulated `horizon` quarters ahead; the
    quantiles of the simulated sum, times `4 / horizon`, are in the unit of `y`. A country with no first training
    quarter, with fewer than `GARCH_MIN_ROWS` changes or whose fit fails gets a row of NaN.
    """
    countries = pd.Index(list(growth1), name="country")
    forecasts = {}
    for country, series in growth1.items():
        if country not in first_quarter:
            continue
        changes = series.loc[first_quarter[country] :] / 4
        sums = us_models.garch(None, None, changes, horizon, quantiles, min_rows=GARCH_MIN_ROWS)
        forecasts[country] = {q: value * 4 / horizon for q, value in sums.items()}
    return _table(forecasts, countries, quantiles)


# the predictors of each pooled model, beside the country's own effect
MODEL_COLUMNS: dict[str, tuple[str, ...]] = {
    "own_history": ("growth4", "growth1"),
    "stress": ("growth4", "growth1", "stress"),
    "bank_credit": ("growth4", "growth1", "stress", "bank8"),
    "total_credit": ("growth4", "growth1", "stress", "total8"),
}
MODELS: dict[str, PanelModel] = {
    "unconditional": unconditional,
    **{name: pooled(columns) for name, columns in MODEL_COLUMNS.items()},
}
