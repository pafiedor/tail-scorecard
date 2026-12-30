"""The five forecasting models, and the reordering of quantile forecasts that cross.

Each model takes the training panel, the feature row of the forecast month, the target's monthly log changes
known at the origin, the horizon in months and the quantiles, and returns one forecast per quantile. A model
that cannot forecast (too little data, a feature it needs missing, a fit that fails, a GARCH fit that does not
converge) returns NaN for every quantile; it never raises for those reasons. A quantile regression that stops
at statsmodels' iteration limit is a fit: the model forecasts from the estimate statsmodels returns
(docs/DEVIATIONS.md, 2026-12-19).
"""

import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
from arch import arch_model
from arch.univariate import StudentsT
from statsmodels.regression.quantile_regression import QuantReg

MIN_ROWS = 120
GARCH_PATHS = 5_000
GARCH_SEED = 20261219

Forecast = dict[float, float]
Model = Callable[[pd.DataFrame, pd.Series, pd.Series, int, tuple[float, ...]], Forecast]


def _missing(quantiles: tuple[float, ...]) -> Forecast:
    return {q: float("nan") for q in quantiles}


def unconditional(
    train: pd.DataFrame, now: pd.Series, monthly: pd.Series, horizon: int, quantiles: tuple[float, ...]
) -> Forecast:
    """The quantiles of the outcomes in the training panel, whatever the features say."""
    y = train["y"].dropna().to_numpy()
    if len(y) < MIN_ROWS:
        return _missing(quantiles)
    return {q: float(value) for q, value in zip(quantiles, np.quantile(y, quantiles), strict=True)}


def quantile_coefficients(y: np.ndarray, exog: np.ndarray, quantiles: tuple[float, ...]) -> list[np.ndarray] | None:
    """The coefficients of the quantile regression of `y` on `exog`, one array per quantile.

    None when the columns of `exog` are linearly dependent or the fit raises. An estimate at statsmodels'
    iteration limit is returned as it is.
    """
    if np.linalg.matrix_rank(exog) < exog.shape[1]:  # coefficients not pinned down: no forecast
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the iteration limit included: its estimate is used
        try:
            regression = QuantReg(y, exog)
            return [regression.fit(q=q).params for q in quantiles]
        except Exception:  # whatever statsmodels raises from a fit means no forecast
            return None


def _quantile_regression(columns: tuple[str, ...]) -> Model:
    """A model that regresses `y` on a constant and `columns`, one quantile at a time."""
    names = list(columns)

    def model(
        train: pd.DataFrame, now: pd.Series, monthly: pd.Series, horizon: int, quantiles: tuple[float, ...]
    ) -> Forecast:
        rows = train[[*names, "y"]].dropna().to_numpy(dtype=float)
        at = np.concatenate([[1.0], now.reindex(names).to_numpy(dtype=float)])
        if len(rows) < MIN_ROWS or np.isnan(at).any():
            return _missing(quantiles)
        exog = np.column_stack([np.ones(len(rows)), rows[:, :-1]])
        params = quantile_coefficients(rows[:, -1], exog, quantiles)
        if params is None:
            return _missing(quantiles)
        forecast = {q: float(at @ beta) for q, beta in zip(quantiles, params, strict=True)}
        return forecast if np.isfinite(list(forecast.values())).all() else _missing(quantiles)

    return model


def garch(
    train: pd.DataFrame,
    now: pd.Series,
    monthly: pd.Series,
    horizon: int,
    quantiles: tuple[float, ...],
    *,
    min_rows: int = MIN_ROWS,
) -> Forecast:
    """AR(1) with GARCH(1,1) Student-t errors on the monthly changes, simulated `horizon` months ahead.

    The forecast is the quantile, across the simulated paths, of the sum of the monthly changes. Fewer than
    `min_rows` changes give no forecast. The changes need not be monthly: the horizon is in their periods.
    """
    changes = monthly.dropna().to_numpy(dtype=float)
    if len(changes) < min_rows:
        return _missing(quantiles)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = arch_model(changes, mean="AR", lags=1, vol="GARCH", p=1, q=1, dist="t")
            model.distribution = StudentsT(seed=GARCH_SEED)
            result = model.fit(disp="off", show_warning=False)
            if result.convergence_flag != 0:
                return _missing(quantiles)
            simulated = result.forecast(horizon=horizon, method="simulation", simulations=GARCH_PATHS)
            totals = simulated.simulations.values[-1].sum(axis=1)
        except Exception:  # whatever arch raises from the fit or the simulation means no forecast
            return _missing(quantiles)
    if not np.isfinite(totals).all():
        return _missing(quantiles)
    return {q: float(value) for q, value in zip(quantiles, np.quantile(totals, quantiles), strict=True)}


MODELS: dict[str, Model] = {
    "unconditional": unconditional,
    "own_history": _quantile_regression(("infl12", "infl3")),
    "signals": _quantile_regression(("infl12", "infl3", "unrate", "oil12")),
    "signals_supply": _quantile_regression(("infl12", "infl3", "unrate", "oil12", "gscpi")),
    "garch": garch,
}


def reorder(forecasts: Forecast) -> tuple[Forecast, bool]:
    """The forecasts with their values sorted to be non-decreasing in the quantile, and whether any moved.

    Forecasts with a missing value are returned as they are.
    """
    quantiles = sorted(forecasts)
    values = [forecasts[q] for q in quantiles]
    if np.isnan(values).any():
        return dict(forecasts), False
    ordered = sorted(values)
    return dict(zip(quantiles, ordered, strict=True)), ordered != values
