import math
import warnings

import numpy as np
import pandas as pd
import pytest
from arch.univariate.base import ARCHModel
from statsmodels.regression.quantile_regression import QuantReg
from statsmodels.tools.sm_exceptions import IterationLimitWarning

from tail_scorecard.eu_growth.features import FEATURE_COLUMNS
from tail_scorecard.eu_growth.models import GARCH_MIN_ROWS, MODELS, garch, pooled, unconditional
from tail_scorecard.us_costs import models as us_models

QUANTILES = (0.1, 0.25, 0.5)
REGRESSIONS = ("own_history", "stress", "bank_credit", "total_credit")
NORMAL_10 = -1.2816


def quarters(periods):
    return pd.date_range("1960-01-01", periods=periods, freq="QS")


def panel(rng, effects, rows=400, slope=0.0, noise=1.0):
    """Training rows in the format of `same_rows`: `y = effect + slope * growth4 + noise`, all else noise."""
    frames = []
    for country, effect in effects.items():
        frame = pd.DataFrame(rng.standard_normal((rows, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
        frame.index = quarters(rows)
        frame["y"] = effect + slope * frame["growth4"] + noise * rng.standard_normal(rows)
        frame.insert(0, "country", country)
        frames.append(frame)
    return pd.concat(frames)


def feature_rows(countries, **values):
    """One row of features per country, all zero except `values`."""
    now = pd.DataFrame(0.0, index=pd.Index(countries, name="country"), columns=FEATURE_COLUMNS)
    return now.assign(**values)


def panel_with_known_effects(slope, effects):
    return panel(np.random.default_rng(1), effects, slope=slope), feature_rows(list(effects))


def spy_on_quantreg(monkeypatch):
    """The number of observations of every quantile regression fitted from here on."""
    seen = []

    def recording(self, q=0.5, **kwargs):
        seen.append(len(self.endog))
        return fit(self, q=q, **kwargs)

    fit = QuantReg.fit
    monkeypatch.setattr(QuantReg, "fit", recording)
    return seen


def test_the_panel_models_are_the_five_the_spec_names():
    assert list(MODELS) == ["unconditional", "own_history", "stress", "bank_credit", "total_credit"]


def test_pooled_recovers_a_fixed_effect_and_a_slope():
    train, now = panel_with_known_effects(slope=0.5, effects={"a": 1.0, "b": 3.0})  # symmetric noise
    out = pooled(("growth4",))(train, now, (0.5,))
    assert out.loc["b", 0.5] - out.loc["a", 0.5] == pytest.approx(2.0, abs=0.15)
    assert out.loc["a", 0.5] == pytest.approx(1.0, abs=0.15)
    steeper = pooled(("growth4",))(train, now.assign(growth4=2.0), (0.5,))
    assert steeper.loc["a", 0.5] - out.loc["a", 0.5] == pytest.approx(1.0, abs=0.15)


def test_pooled_recovers_a_lower_quantile_and_returns_one_column_per_quantile():
    train, now = panel_with_known_effects(slope=0.0, effects={"a": 1.0, "b": 3.0})
    out = MODELS["own_history"](train, now, QUANTILES)
    assert list(out.columns) == list(QUANTILES)
    assert list(out.index) == ["a", "b"]
    assert out.index.name == "country"
    assert out.loc["b", 0.1] == pytest.approx(3.0 + NORMAL_10, abs=0.2)
    assert (out[0.1] < out[0.25]).all() and (out[0.25] < out[0.5]).all()


def test_every_regression_model_uses_exactly_the_rows_it_is_given(monkeypatch):
    train, now = panel_with_known_effects(slope=0.5, effects={"a": 1.0, "b": 3.0})
    seen = spy_on_quantreg(monkeypatch)
    for name in REGRESSIONS:
        MODELS[name](train, now, (0.1,))
    assert len(seen) == len(REGRESSIONS)
    assert set(seen) == {len(train)}


def test_each_model_uses_its_own_columns_and_no_others():
    rng = np.random.default_rng(2)
    train = panel(rng, {"a": 0.0, "b": 0.0})
    for column in ("stress", "bank8", "total8"):
        train["y"] += 2.0 * train[column]
    low = feature_rows(["a", "b"])
    moved_by = {}
    for name in REGRESSIONS:
        base = MODELS[name](train, low, (0.5,)).loc["a", 0.5]
        moved_by[name] = {
            column: abs(MODELS[name](train, low.assign(**{column: 1.0}), (0.5,)).loc["a", 0.5] - base) > 1.0
            for column in ("stress", "bank8", "total8")
        }
    assert moved_by == {
        "own_history": {"stress": False, "bank8": False, "total8": False},
        "stress": {"stress": True, "bank8": False, "total8": False},
        "bank_credit": {"stress": True, "bank8": True, "total8": False},
        "total_credit": {"stress": True, "bank8": False, "total8": True},
    }


def test_unconditional_is_each_countrys_own_quantiles():
    rng = np.random.default_rng(3)
    train = panel(rng, {"a": 1.0, "b": 3.0}, rows=80)
    out = unconditional(train, feature_rows(["a", "b"]), QUANTILES)
    assert MODELS["unconditional"] is unconditional
    assert list(out.columns) == list(QUANTILES)
    for country in ("a", "b"):
        expected = np.quantile(train.loc[train["country"] == country, "y"], QUANTILES)
        assert out.loc[country].to_numpy() == pytest.approx(expected)


def test_a_country_absent_from_the_training_rows_gets_a_missing_row():
    train, _ = panel_with_known_effects(slope=0.5, effects={"a": 1.0, "b": 3.0})
    now = feature_rows(["a", "late", "b"])
    for name, model in MODELS.items():
        out = model(train, now, QUANTILES)
        assert list(out.index) == ["a", "late", "b"], name
        assert out.loc["late"].isna().all(), name
        assert out.loc[["a", "b"]].notna().all(axis=None), name
        alone = model(train, feature_rows(["a", "b"]), QUANTILES)
        pd.testing.assert_frame_equal(out.loc[["a", "b"]], alone)


def test_a_missing_feature_gives_a_missing_row_only_to_the_models_that_need_it():
    train, now = panel_with_known_effects(slope=0.5, effects={"a": 1.0, "b": 3.0})
    now.loc["a", "total8"] = np.nan
    missing = {name: bool(model(train, now, QUANTILES).loc["a"].isna().all()) for name, model in MODELS.items()}
    assert missing == {
        "unconditional": False,
        "own_history": False,
        "stress": False,
        "bank_credit": False,
        "total_credit": True,
    }
    assert MODELS["total_credit"](train, now, QUANTILES).loc["b"].notna().all()


def test_a_rank_deficient_design_gives_missing_not_an_error():
    train, now = panel_with_known_effects(slope=0.5, effects={"a": 1.0, "b": 3.0})
    train["growth1"] = 2.0 * train["growth4"]
    out = MODELS["own_history"](train, now, QUANTILES)
    assert list(out.index) == ["a", "b"]
    assert out.isna().all(axis=None)


def test_no_training_rows_gives_missing_not_an_error():
    train, now = panel_with_known_effects(slope=0.5, effects={"a": 1.0, "b": 3.0})
    for name, model in MODELS.items():
        out = model(train.iloc[:0], now, QUANTILES)
        assert list(out.index) == ["a", "b"], name
        assert out.isna().all(axis=None), name


def test_a_fit_that_raises_or_is_not_finite_gives_missing(monkeypatch):
    train, now = panel_with_known_effects(slope=0.5, effects={"a": 1.0, "b": 3.0})

    def not_finite(self, q=0.5, **kwargs):
        result = fit(self, q=q, **kwargs)
        result.params[:] = np.inf
        return result

    fit = QuantReg.fit
    monkeypatch.setattr(QuantReg, "fit", not_finite)
    assert MODELS["stress"](train, now, QUANTILES).isna().all(axis=None)

    def raises(self, q=0.5, **kwargs):
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(QuantReg, "fit", raises)
    assert MODELS["stress"](train, now, QUANTILES).isna().all(axis=None)


def test_an_estimate_at_the_iteration_limit_is_used(monkeypatch):
    train, now = panel_with_known_effects(slope=0.5, effects={"a": 1.0, "b": 3.0})
    expected = MODELS["stress"](train, now, QUANTILES)

    def stops_early(self, q=0.5, **kwargs):
        warnings.warn("Maximum number of iterations (1000) reached.", IterationLimitWarning, stacklevel=1)
        return fit(self, q=q, **kwargs)

    fit = QuantReg.fit
    monkeypatch.setattr(QuantReg, "fit", stops_early)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the warning stays inside the model
        out = MODELS["stress"](train, now, QUANTILES)
    assert out.notna().all(axis=None)
    pd.testing.assert_frame_equal(out, expected)


def test_forecasts_that_cross_are_reordered_per_country(monkeypatch):
    train, now = panel_with_known_effects(slope=0.5, effects={"a": 1.0, "b": 3.0})

    def falling(self, q=0.5, **kwargs):
        result = fit(self, q=q, **kwargs)
        result.params[:] = [-q, -2 * q, 0.0]  # the two country effects, then the slope
        return result

    fit = QuantReg.fit
    monkeypatch.setattr(QuantReg, "fit", falling)
    out = pooled(("growth4",))(train, now, QUANTILES)
    assert list(out.loc["a"]) == [-0.5, -0.25, -0.1]
    assert list(out.loc["b"]) == [-1.0, -0.5, -0.2]


def growth_series(rng, periods, mean=2.0, sd=3.0):
    return pd.Series(mean + sd * rng.standard_normal(periods), index=quarters(periods))


def test_garch_is_average_annualised_growth_over_the_horizon():
    rng = np.random.default_rng(4)
    growth1 = {"a": growth_series(rng, 600), "b": growth_series(rng, 600, mean=-1.0)}
    first = {country: series.index[0] for country, series in growth1.items()}
    for horizon in (4, 12):
        out = garch(growth1, first, horizon, QUANTILES)
        assert list(out.columns) == list(QUANTILES)
        assert list(out.index) == ["a", "b"]
        assert out.index.name == "country"
        assert out.loc["a", 0.5] == pytest.approx(2.0, abs=0.4)
        assert out.loc["b", 0.5] == pytest.approx(-1.0, abs=0.4)
        assert out.loc["a", 0.1] - out.loc["a", 0.5] == pytest.approx(NORMAL_10 * 3.0 / math.sqrt(horizon), abs=0.4)
    pd.testing.assert_frame_equal(garch(growth1, first, 12, QUANTILES), out)


def test_garch_reads_growth_from_the_first_training_quarter_only():
    rng = np.random.default_rng(5)
    series = growth_series(rng, 300)
    start = series.index[100]
    wild = series.copy()
    wild.iloc[:100] = 50.0 * rng.standard_normal(100)
    out = garch({"a": wild}, {"a": start}, 4, QUANTILES)
    assert out.notna().all(axis=None)
    pd.testing.assert_frame_equal(out, garch({"a": series.loc[start:]}, {"a": start}, 4, QUANTILES))
    assert not out.equals(garch({"a": wild}, {"a": wild.index[0]}, 4, QUANTILES))


def test_garch_needs_sixty_quarters_and_a_first_training_quarter():
    rng = np.random.default_rng(6)
    series = growth_series(rng, 200)
    assert GARCH_MIN_ROWS == 60
    growth1 = {"enough": series.iloc[:60], "short": series.iloc[:59], "late": series}
    first = {"enough": series.index[0], "short": series.index[0]}
    out = garch(growth1, first, 4, QUANTILES)
    assert list(out.index) == ["enough", "short", "late"]
    assert out.loc["enough"].notna().all()
    assert out.loc["short"].isna().all()
    assert out.loc["late"].isna().all()


def test_garch_failure_gives_missing_not_an_error():
    out = garch({"a": pd.Series([np.nan] * 200, index=quarters(200))}, {"a": quarters(200)[0]}, 4, (0.1, 0.5))
    assert out.loc["a"].isna().all()


def test_a_garch_fit_that_raises_or_does_not_converge_gives_missing(monkeypatch):
    rng = np.random.default_rng(7)
    growth1 = {"a": growth_series(rng, 200)}
    first = {"a": growth1["a"].index[0]}

    def not_converged(self, **kwargs):
        result = fit(self, **kwargs)
        result.optimization_result.status = 9
        return result

    fit = ARCHModel.fit
    monkeypatch.setattr(ARCHModel, "fit", not_converged)
    assert garch(growth1, first, 4, QUANTILES).isna().all(axis=None)

    def broken(self, **kwargs):
        raise np.linalg.LinAlgError("singular matrix")

    monkeypatch.setattr(ARCHModel, "fit", broken)
    assert garch(growth1, first, 4, QUANTILES).isna().all(axis=None)


def test_the_first_applications_garch_still_needs_120_unless_told_otherwise():
    rng = np.random.default_rng(8)
    monthly = pd.Series(rng.standard_normal(100), index=pd.date_range("1970-01-01", periods=100, freq="MS"))
    refused = us_models.garch(pd.DataFrame(), pd.Series(dtype=float), monthly, 4, QUANTILES)
    assert all(math.isnan(value) for value in refused.values())
    allowed = us_models.garch(pd.DataFrame(), pd.Series(dtype=float), monthly, 4, QUANTILES, min_rows=60)
    assert all(math.isfinite(value) for value in allowed.values())
    too_few = us_models.garch(pd.DataFrame(), pd.Series(dtype=float), monthly.iloc[:59], 4, QUANTILES, min_rows=60)
    assert all(math.isnan(value) for value in too_few.values())
