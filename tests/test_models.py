import math
import warnings

import numpy as np
import pandas as pd
from arch.univariate.base import ARCHModel
from statsmodels.tools.sm_exceptions import IterationLimitWarning

from tail_scorecard.us_costs import models
from tail_scorecard.us_costs.models import MODELS, reorder

QUANTILES = (0.5, 0.9, 0.95)
REGRESSIONS = ("own_history", "signals", "signals_supply")
NORMAL_90 = 1.2816


def panel(rng, rows, **columns):
    """A training panel of `rows` rows: standard normal noise in every column not given."""
    names = ["infl12", "infl3", "unrate", "oil12", "gscpi", "y"]
    return pd.DataFrame({name: columns.get(name, rng.standard_normal(rows)) for name in names})


def feature_row(**values):
    return pd.Series({"infl12": 0.0, "infl3": 0.0, "unrate": 0.0, "oil12": 0.0, "gscpi": 0.0} | values)


def changes(rng, rows):
    return pd.Series(rng.standard_normal(rows), index=pd.date_range("1970-01-01", periods=rows, freq="MS"))


def test_the_models_are_the_five_the_spec_names():
    assert list(MODELS) == ["unconditional", "own_history", "signals", "signals_supply", "garch"]


def test_unconditional_recovers_a_normal_quantile():
    rng = np.random.default_rng(1)
    train = panel(rng, 20_000)
    forecast = MODELS["unconditional"](train, feature_row(), changes(rng, 200), 12, QUANTILES)
    assert list(forecast) == list(QUANTILES)
    assert abs(forecast[0.9] - NORMAL_90) < 0.05


def test_own_history_recovers_a_conditional_quantile():
    rng = np.random.default_rng(2)
    infl12 = rng.uniform(0, 2, 5_000)
    y = 1 + 2 * infl12 + (1 + 0.5 * infl12) * rng.standard_normal(5_000)
    train = panel(rng, 5_000, infl12=infl12, y=y)
    forecast = MODELS["own_history"](train, feature_row(infl12=1.0), changes(rng, 200), 12, QUANTILES)
    assert abs(forecast[0.9] - 4.922) < 0.15


def test_signals_uses_its_extra_columns():
    rng = np.random.default_rng(3)
    unrate = rng.uniform(0, 4, 2_000)
    train = panel(rng, 2_000, unrate=unrate, y=3 * unrate + rng.standard_normal(2_000))
    monthly = changes(rng, 200)
    high = MODELS["signals"](train, feature_row(unrate=2.0), monthly, 12, QUANTILES)
    low = MODELS["signals"](train, feature_row(unrate=0.0), monthly, 12, QUANTILES)
    assert high[0.5] - low[0.5] > 1
    own_high = MODELS["own_history"](train, feature_row(unrate=2.0), monthly, 12, QUANTILES)
    own_low = MODELS["own_history"](train, feature_row(unrate=0.0), monthly, 12, QUANTILES)
    assert own_high == own_low


def test_garch_matches_the_iid_case():
    rng = np.random.default_rng(4)
    train = panel(rng, 200)
    monthly = changes(rng, 600)
    forecast = MODELS["garch"](train, feature_row(), monthly, 12, QUANTILES)
    assert abs(forecast[0.9] - NORMAL_90 * math.sqrt(12)) < 0.6
    assert forecast[0.5] < forecast[0.9] < forecast[0.95]
    assert MODELS["garch"](train, feature_row(), monthly, 12, QUANTILES) == forecast


def test_garch_ignores_months_with_no_change():
    rng = np.random.default_rng(5)
    monthly = changes(rng, 600)
    with_gap = pd.concat([pd.Series([np.nan], index=[monthly.index[0] - pd.DateOffset(months=1)]), monthly])
    train = panel(rng, 200)
    assert MODELS["garch"](train, feature_row(), with_gap, 3, QUANTILES) == MODELS["garch"](
        train, feature_row(), monthly, 3, QUANTILES
    )


def test_too_few_rows_gives_nan_not_an_error():
    rng = np.random.default_rng(6)
    train = panel(rng, 50)
    for name in ("unconditional", *REGRESSIONS):
        forecast = MODELS[name](train, feature_row(), changes(rng, 600), 12, QUANTILES)
        assert list(forecast) == list(QUANTILES), name
        assert all(math.isnan(value) for value in forecast.values()), name
    forecast = MODELS["garch"](panel(rng, 500), feature_row(), changes(rng, 50), 12, QUANTILES)
    assert list(forecast) == list(QUANTILES)
    assert all(math.isnan(value) for value in forecast.values())


def test_quantile_regression_at_the_iteration_limit_forecasts_from_the_estimate(monkeypatch):
    rng = np.random.default_rng(10)
    train = panel(rng, 400)
    monthly = changes(rng, 400)
    expected = MODELS["signals"](train, feature_row(), monthly, 12, QUANTILES)

    def stops_early(self, q=0.5, **kwargs):
        warnings.warn("Maximum number of iterations (1000) reached.", IterationLimitWarning, stacklevel=1)
        return fit_quantile(self, q=q, **kwargs)

    fit_quantile = models.QuantReg.fit
    monkeypatch.setattr(models.QuantReg, "fit", stops_early)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the warning stays inside the model
        forecast = MODELS["signals"](train, feature_row(), monthly, 12, QUANTILES)
    assert all(math.isfinite(value) for value in forecast.values())
    assert forecast == expected


def test_a_fit_that_fails_or_does_not_converge_gives_nan(monkeypatch):
    rng = np.random.default_rng(10)
    train = panel(rng, 400)
    monthly = changes(rng, 400)

    def raises(self, q=0.5, **kwargs):
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(models.QuantReg, "fit", raises)
    assert all(math.isnan(v) for v in MODELS["signals"](train, feature_row(), monthly, 12, QUANTILES).values())

    def not_finite(self, q=0.5, **kwargs):
        result = fit_quantile(self, q=q, **kwargs)
        result.params[:] = np.inf
        return result

    fit_quantile = models.QuantReg.fit
    monkeypatch.setattr(models.QuantReg, "fit", not_finite)
    assert all(math.isnan(v) for v in MODELS["signals"](train, feature_row(), monthly, 12, QUANTILES).values())

    def not_converged(self, **kwargs):
        result = fit_garch(self, **kwargs)
        result.optimization_result.status = 9
        flags.append(result.convergence_flag)
        return result

    flags = []
    fit_garch = ARCHModel.fit
    monkeypatch.setattr(ARCHModel, "fit", not_converged)
    assert all(math.isnan(v) for v in MODELS["garch"](train, feature_row(), monthly, 12, QUANTILES).values())
    assert flags == [9]

    def broken(self, **kwargs):
        raise np.linalg.LinAlgError("singular matrix")

    monkeypatch.setattr(ARCHModel, "fit", broken)
    assert all(math.isnan(v) for v in MODELS["garch"](train, feature_row(), monthly, 12, QUANTILES).values())


def test_rows_missing_a_models_columns_are_left_out():
    rng = np.random.default_rng(7)
    gscpi = rng.standard_normal(400)
    full = panel(rng, 400, gscpi=gscpi)
    gappy = full.assign(gscpi=np.where(np.arange(400) < 200, np.nan, gscpi))
    monthly = changes(rng, 200)
    supply = MODELS["signals_supply"](gappy, feature_row(), monthly, 12, QUANTILES)
    assert all(math.isfinite(value) for value in supply.values())
    assert supply == MODELS["signals_supply"](full.iloc[200:], feature_row(), monthly, 12, QUANTILES)
    assert MODELS["own_history"](gappy, feature_row(), monthly, 12, QUANTILES) == MODELS["own_history"](
        full, feature_row(), monthly, 12, QUANTILES
    )
    short = full.assign(gscpi=np.where(np.arange(400) < 300, np.nan, gscpi))
    assert all(math.isnan(v) for v in MODELS["signals_supply"](short, feature_row(), monthly, 12, QUANTILES).values())


def test_a_column_that_does_not_vary_gives_nan_not_an_arbitrary_forecast():
    rng = np.random.default_rng(9)
    train = panel(rng, 400, infl3=np.ones(400))
    forecast = MODELS["own_history"](train, feature_row(), changes(rng, 200), 12, QUANTILES)
    assert all(math.isnan(value) for value in forecast.values())


def test_a_feature_missing_now_gives_nan_from_the_models_that_use_it():
    rng = np.random.default_rng(8)
    train = panel(rng, 400)
    monthly = changes(rng, 200)
    now = feature_row(gscpi=np.nan)
    assert all(math.isnan(v) for v in MODELS["signals_supply"](train, now, monthly, 12, QUANTILES).values())
    for name in ("unconditional", "own_history", "signals"):
        assert all(math.isfinite(v) for v in MODELS[name](train, now, monthly, 12, QUANTILES).values()), name


def test_reorder():
    assert reorder({0.5: 1.0, 0.9: 3.0, 0.95: 2.5}) == ({0.5: 1.0, 0.9: 2.5, 0.95: 3.0}, True)
    assert reorder({0.5: 1.0, 0.9: 2.5, 0.95: 3.0}) == ({0.5: 1.0, 0.9: 2.5, 0.95: 3.0}, False)
    forecasts, moved = reorder({0.5: math.nan, 0.9: math.nan, 0.95: math.nan})
    assert not moved
    assert all(math.isnan(value) for value in forecasts.values())
