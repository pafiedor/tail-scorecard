import numpy as np
import pandas as pd
import pytest
from synthetic import PUB_LAG_MONTHS, START, TARGETS, make_cache, make_registry, vintages_from

from tail_scorecard.sources import OPEN_END
from tail_scorecard.us_costs import backtest
from tail_scorecard.us_costs.backtest import attach_outcomes, run_backtest
from tail_scorecard.us_costs.models import MODELS

T = pd.Timestamp
COLUMNS = [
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
FIRST_BASE = (START.to_period("M") + 239).to_timestamp()  # the 240th observation
FIRST_ORIGIN = (START.to_period("M") + 240).end_time.normalize()  # the month end after its first print
T0 = (START.to_period("M") + 279).end_time.normalize()  # a month end two thirds through 420 months
AFTER_EVERYTHING = T("2030-01-01")


@pytest.fixture(scope="module")
def registry():
    return make_registry()


@pytest.fixture(scope="module")
def cache():
    return make_cache()


@pytest.fixture(scope="module")
def run(cache, registry):
    """Both targets, every origin up to T0."""
    return run_backtest(cache, registry, last_origin=T0)


def only(forecasts, target):
    return forecasts[forecasts["target"] == target].reset_index(drop=True)


def scaled(frame, rows):
    out = frame.copy()
    out.loc[rows, "value"] = out.loc[rows, "value"] * 10
    return out


def test_forecast_table_has_every_combination(run):
    forecasts, notes = run
    assert list(forecasts.columns) == COLUMNS
    assert list(notes.columns) == ["target", "note"]
    assert notes.empty
    assert set(forecasts["target"]) == set(TARGETS)
    assert dict(zip(forecasts["target"], forecasts["family"], strict=True)) == {
        "target_a": "property",
        "target_b": "casualty",
    }
    for (_target, _origin), rows in forecasts.groupby(["target", "origin"]):
        combos = set(zip(rows["horizon"], rows["quantile"], rows["model"], strict=True))
        assert len(rows) == 30
        assert combos == {(h, q, m) for h in (3, 12) for q in (0.5, 0.9, 0.95) for m in MODELS}
    assert forecasts.groupby("target")["origin"].nunique().to_dict() == {"target_a": 40, "target_b": 40}
    # a quantile regression that does not converge gives no forecast; the benchmark always has one
    assert forecasts.loc[forecasts["model"] == "unconditional", "forecast"].notna().all()
    assert (forecasts.groupby("model")["forecast"].agg(lambda f: f.notna().mean()) > 0.8).all()
    assert (forecasts["origin"] == forecasts["origin"] + pd.offsets.MonthEnd(0)).all()
    months_ahead = forecasts["outcome_month"].dt.to_period("M").astype("int64") - forecasts["base_month"].dt.to_period(
        "M"
    ).astype("int64")
    assert (months_ahead == forecasts["horizon"]).all()
    assert forecasts["reordered"].dtype == bool
    assert (forecasts["n_train"] > 0).all()


def test_stored_forecasts_do_not_cross(run):
    forecasts, _ = run
    wide = forecasts.pivot_table(index=["target", "origin", "horizon", "model"], columns="quantile", values="forecast")
    assert (wide[0.5] <= wide[0.9]).all() and (wide[0.9] <= wide[0.95]).all()


def test_no_look_ahead(cache, registry, run):
    assert (run[0]["mode"] == "vintage").all()
    later = {key: scaled(frame, frame["realtime_start"] > T0) for key, frame in cache.items()}
    assert not later["target_a"].equals(cache["target_a"])
    forecasts, _ = run_backtest(later, registry, targets=["target_a"], last_origin=T0)
    pd.testing.assert_frame_equal(forecasts, only(run[0], "target_a"))


def test_what_was_known_at_the_origin_does_matter(cache, registry, run):
    """The look-ahead tests have teeth: changing the last value known at an origin changes its forecasts."""
    frame = cache["target_a"]
    newest_known = (frame["obs_date"] == FIRST_BASE) & (frame["realtime_start"] <= FIRST_ORIGIN)
    assert newest_known.sum() == 1
    known = dict(cache, target_a=scaled(frame, newest_known))
    forecasts, _ = run_backtest(known, registry, targets=["target_a"], last_origin=FIRST_ORIGIN)
    before = only(run[0], "target_a")
    before = before[before["origin"] == FIRST_ORIGIN]
    assert len(forecasts) == len(before) == 30
    assert not np.allclose(forecasts["forecast"], before["forecast"], equal_nan=True)


def test_no_look_ahead_in_lagged_mode(cache, registry):
    single = {key: vintages_from(frame, AFTER_EVERYTHING) for key, frame in cache.items()}
    cutoff = (T0.to_period("M") - PUB_LAG_MONTHS).to_timestamp()
    later = {key: scaled(frame, frame["obs_date"] > cutoff) for key, frame in single.items()}
    a, _ = run_backtest(single, registry, targets=["target_a"], last_origin=T0)
    b, _ = run_backtest(later, registry, targets=["target_a"], last_origin=T0)
    assert len(a) == 40 * 30
    assert (a["mode"] == "lagged").all()
    assert a["forecast"].notna().any()
    pd.testing.assert_frame_equal(a, b)


def test_first_origin_waits_for_240_months(run):
    forecasts, _ = run
    for target in TARGETS:
        first = only(forecasts, target).sort_values("origin").iloc[0]
        assert first["origin"] == FIRST_ORIGIN
        assert first["base_month"] == FIRST_BASE


def test_short_target_is_dropped_with_a_note(cache, registry):
    months = pd.date_range(START, periods=300, freq="MS")
    short = dict(cache, target_a=cache["target_a"][cache["target_a"]["obs_date"].isin(months)].reset_index(drop=True))
    forecasts, notes = run_backtest(short, registry, targets=["target_a"], last_origin=FIRST_ORIGIN)
    assert forecasts.empty
    assert list(forecasts.columns) == COLUMNS
    assert list(notes["target"]) == ["target_a"]
    assert "300" in notes["note"].iloc[0] and "360" in notes["note"].iloc[0]


def test_target_missing_from_the_cache_is_dropped_with_a_note(cache, registry):
    without = {key: frame for key, frame in cache.items() if key != "target_a"}
    forecasts, notes = run_backtest(without, registry, targets=["target_a"], last_origin=FIRST_ORIGIN)
    assert forecasts.empty
    assert list(notes["target"]) == ["target_a"]
    assert "cache" in notes["note"].iloc[0]


def test_mode_is_lagged_before_the_first_vintage(cache, registry):
    archive_starts = FIRST_ORIGIN + pd.DateOffset(days=45)  # between the second and third origins
    late = {key: vintages_from(frame, archive_starts) for key, frame in cache.items()}
    last = FIRST_ORIGIN + pd.offsets.MonthEnd(3)
    forecasts, _ = run_backtest(late, registry, targets=["target_a"], last_origin=last)
    modes = forecasts.groupby("origin")["mode"].agg(lambda m: "/".join(sorted(set(m))))
    assert modes.index.min() == FIRST_ORIGIN
    assert (modes[modes.index < archive_starts] == "lagged").all()
    assert (modes[modes.index >= archive_starts] == "vintage").all()
    assert set(modes) == {"lagged", "vintage"}


def test_mode_is_lagged_only_for_the_models_that_use_a_lagged_series(cache, registry):
    late_supply = dict(cache, gscpi=vintages_from(cache["gscpi"], AFTER_EVERYTHING))
    forecasts, _ = run_backtest(late_supply, registry, targets=["target_a"], last_origin=FIRST_ORIGIN)
    modes = forecasts.groupby("model")["mode"].agg(lambda m: "/".join(sorted(set(m)))).to_dict()
    assert modes == {
        "unconditional": "vintage",
        "own_history": "vintage",
        "garch": "vintage",
        "signals": "vintage",
        "signals_supply": "lagged",
    }
    late_oil = dict(cache, oil=vintages_from(cache["oil"], AFTER_EVERYTHING))
    forecasts, _ = run_backtest(late_oil, registry, targets=["target_a"], last_origin=FIRST_ORIGIN)
    modes = forecasts.groupby("model")["mode"].agg(lambda m: "/".join(sorted(set(m)))).to_dict()
    assert modes == {
        "unconditional": "vintage",
        "own_history": "vintage",
        "garch": "vintage",
        "signals": "lagged",
        "signals_supply": "lagged",
    }


def test_model_without_a_forecast_keeps_its_rows(cache, registry, monkeypatch):
    def cannot(train, now, monthly, horizon, quantiles):
        return {q: float("nan") for q in quantiles}

    monkeypatch.setattr(backtest, "MODELS", dict(MODELS, garch=cannot))
    forecasts, _ = run_backtest(cache, registry, targets=["target_a"], last_origin=FIRST_ORIGIN)
    assert len(forecasts) == 30
    garch = forecasts[forecasts["model"] == "garch"]
    assert len(garch) == 6
    assert garch["forecast"].isna().all()
    assert not garch["reordered"].any()
    assert forecasts.loc[forecasts["model"] == "unconditional", "forecast"].notna().all()


def test_crossing_forecasts_are_stored_reordered_and_flagged(cache, registry, monkeypatch):
    def crossing(train, now, monthly, horizon, quantiles):
        return dict(zip(quantiles, (3.0, 2.0, 1.0), strict=True))

    monkeypatch.setattr(backtest, "MODELS", dict(MODELS, garch=crossing))
    forecasts, _ = run_backtest(cache, registry, targets=["target_a"], last_origin=FIRST_ORIGIN)
    garch = forecasts[(forecasts["model"] == "garch") & (forecasts["horizon"] == 3)].sort_values("quantile")
    assert list(garch["forecast"]) == [1.0, 2.0, 3.0]
    assert garch["reordered"].all()


def test_origins_run_to_the_last_month_end_the_target_archive_covers(cache, registry, monkeypatch):
    def cheap(train, now, monthly, horizon, quantiles):
        return {q: 0.0 for q in quantiles}

    monkeypatch.setattr(backtest, "MODELS", {name: cheap for name in MODELS})
    forecasts, _ = run_backtest(cache, registry, targets=["target_a"])
    newest = cache["target_a"]["realtime_start"].max()  # the 15th of a month
    assert forecasts["origin"].max() == newest - pd.offsets.MonthEnd(1)
    origins = forecasts["origin"].drop_duplicates()
    assert list(origins) == list(pd.period_range(FIRST_ORIGIN, origins.max(), freq="M").end_time.normalize())
    final = forecasts[forecasts["origin"] == origins.max()].iloc[0]
    assert final["base_month"] == cache["target_a"]["obs_date"].max()


def test_training_uses_only_outcomes_known_at_the_origin(run):
    forecasts, _ = run
    first = only(forecasts, "target_a")
    first = first[first["origin"] == FIRST_ORIGIN]
    # 240 months known: a change over h months exists for 240 - h of them
    assert first.groupby("horizon")["n_train"].first().to_dict() == {3: 237, 12: 228}


def test_outcome_comes_from_the_latest_vintage(cache):
    frame = cache["target_a"]
    final = frame[frame["realtime_end"] == OPEN_END].set_index("obs_date")["value"]
    first_print = frame[frame["realtime_end"] != OPEN_END].set_index("obs_date")["value"]
    last_month = frame["obs_date"].max()
    forecasts = pd.DataFrame(
        {
            "target": ["target_a", "target_a"],
            "horizon": [12, 12],
            "base_month": [FIRST_BASE, last_month - pd.DateOffset(months=11)],
            "outcome_month": [FIRST_BASE + pd.DateOffset(months=12), last_month + pd.DateOffset(months=1)],
            "forecast": [1.0, 2.0],
        }
    )
    out = attach_outcomes(forecasts, cache)
    assert list(out.columns) == [*forecasts.columns, "outcome"]
    assert "outcome" not in forecasts.columns
    base, end = FIRST_BASE, FIRST_BASE + pd.DateOffset(months=12)
    expected = 100 * (np.log(final[end]) - np.log(final[base]))
    assert out["outcome"].iloc[0] == pytest.approx(expected)
    assert out["outcome"].iloc[0] != pytest.approx(100 * (np.log(first_print[end]) - np.log(first_print[base])))
    assert np.isnan(out["outcome"].iloc[1])  # not yet published


def test_attach_outcomes_on_a_backtest(cache, run):
    out = attach_outcomes(run[0], cache)
    assert len(out) == len(run[0])
    assert out["outcome"].notna().all()
    same_window = out.groupby(["target", "base_month", "outcome_month"])["outcome"].nunique()
    assert (same_window == 1).all()
