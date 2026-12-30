from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from synthetic import START, TARGETS, make_cache, make_level_shift_cache, make_registry

from tail_scorecard.scoring import dm_test, pinball, scorecard
from tail_scorecard.us_costs import backtest, same_rows
from tail_scorecard.us_costs.backtest import HORIZONS, QUANTILES, attach_outcomes, run_backtest
from tail_scorecard.us_costs.same_rows import BENCHMARKS, COLUMNS, same_rows_check, same_rows_forecasts

T = pd.Timestamp
KEYS = ["target", "horizon", "quantile", "origin"]
FIRST_ORIGIN = (START.to_period("M") + 240).end_time.normalize()
SOON_AFTER = (START.to_period("M") + 242).end_time.normalize()  # the third origin


@pytest.fixture(scope="module")
def registry():
    return make_registry()


@pytest.fixture(scope="module")
def shift_cache():
    return make_level_shift_cache()


@pytest.fixture(scope="module")
def shift_forecasts(shift_cache, registry):
    return same_rows_forecasts(shift_cache, registry, targets=["target_a"])


@pytest.fixture(scope="module")
def shift_backtest(shift_cache, registry):
    """The backtest on the level-shift cache, with only the two models the comparison needs."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(backtest, "MODELS", {name: backtest.MODELS[name] for name in ("own_history", "signals_supply")})
        forecasts, _ = run_backtest(shift_cache, registry, targets=["target_a"])
    return attach_outcomes(forecasts, shift_cache)


@pytest.fixture(scope="module")
def shift_check(shift_cache, shift_forecasts, shift_backtest):
    return same_rows_check(attach_outcomes(shift_forecasts, shift_cache), scorecard(shift_backtest))


def one(check, horizon, quantile, benchmark, target="target_a"):
    (row,) = check[
        (check["target"] == target)
        & (check["horizon"] == horizon)
        & (check["quantile"] == quantile)
        & (check["benchmark"] == benchmark)
    ].to_dict("records")
    return row


def test_a_noise_index_beats_the_full_history_only_because_it_is_fitted_on_recent_rows(shift_check, shift_backtest):
    """The target's inflation steps down where the index starts, and the index is noise.

    Against `own_history` fitted on the whole history the index model shows clear skill; against `own_history`
    fitted on the rows the index model is fitted on, it shows none.
    """
    card = scorecard(shift_backtest)
    for quantile in QUANTILES:
        row = one(shift_check, 12, quantile, "own_history")
        published = card[
            (card["horizon"] == 12)
            & (card["quantile"] == quantile)
            & (card["model"] == "signals_supply")
            & (card["sample"] == "full")
        ]["skill_vs_own_history"].iloc[0]

        assert row["published_skill"] == pytest.approx(published)
        assert row["published_skill"] > 0.25
        assert abs(row["skill"]) < 0.08
        assert row["n_origins"] > 40


def test_the_index_model_forecasts_are_the_backtests(shift_forecasts, shift_backtest):
    mine = shift_forecasts[shift_forecasts["model"] == "signals_supply"].set_index(KEYS)["forecast"]
    theirs = shift_backtest[shift_backtest["model"] == "signals_supply"].set_index(KEYS)["forecast"]

    assert mine.notna().sum() > 100
    pd.testing.assert_series_equal(mine.sort_index(), theirs.sort_index())


def test_the_full_history_benchmark_differs_from_the_same_rows_one(shift_forecasts, shift_backtest):
    mine = shift_forecasts[shift_forecasts["model"] == "own_history"].set_index(KEYS)["forecast"]
    theirs = shift_backtest[shift_backtest["model"] == "own_history"].set_index(KEYS)["forecast"]
    both = pd.concat([mine, theirs], axis=1, keys=["same_rows", "full"]).dropna()

    assert len(both) > 100
    assert (both["same_rows"] - both["full"]).abs().min() > 0


def test_the_file_has_numbers_and_no_label(shift_check):
    assert list(shift_check.columns) == COLUMNS
    assert not any(word in column for column in COLUMNS for word in ("verdict", "label", "beat"))
    text = shift_check.to_csv(index=False)
    assert "beat" not in text
    numeric = shift_check.drop(columns=["target", "family", "benchmark"])
    assert all(pd.api.types.is_numeric_dtype(kind) for kind in numeric.dtypes)


def test_the_check_never_reaches_for_the_verdict():
    assert "verdict" not in vars(same_rows)
    source = Path(same_rows.__file__).read_text(encoding="utf-8")
    assert "tail_scorecard.verdict" not in source and "import verdict" not in source


@pytest.fixture(scope="module")
def short_run(registry):
    """Both targets of the ordinary synthetic cache, where the index covers every month, for three origins."""
    cache = make_cache()
    forecasts = same_rows_forecasts(cache, registry, last_origin=SOON_AFTER)
    backtested, _ = run_backtest(cache, registry, last_origin=SOON_AFTER)
    return cache, forecasts, backtested


def test_a_row_for_every_target_horizon_quantile_and_benchmark(short_run):
    cache, forecasts, _ = short_run

    check = same_rows_check(attach_outcomes(forecasts, cache))

    found = list(check[["target", "horizon", "quantile", "benchmark"]].itertuples(index=False, name=None))
    wanted = [(t, h, q, b) for t in TARGETS for h in HORIZONS for q in QUANTILES for b in BENCHMARKS]
    assert sorted(found) == sorted(wanted)
    assert set(check["n_origins"]) == {3}
    assert set(check["family"]) == {"property", "casualty"}
    assert check["skill"].notna().all()
    assert check["dm_p"].isna().all()  # three pairs are too few for the test
    assert check["published_skill"].isna().all()  # no scorecard was given


def test_where_the_index_covers_every_month_the_benchmarks_are_the_backtests(short_run):
    _, forecasts, backtested = short_run

    for name in (*BENCHMARKS, "signals_supply"):
        mine = forecasts[forecasts["model"] == name].set_index(KEYS)["forecast"].sort_index()
        theirs = backtested[backtested["model"] == name].set_index(KEYS)["forecast"].sort_index()
        assert mine.notna().all()
        pd.testing.assert_series_equal(mine, theirs)


def test_forecast_rows_carry_what_scoring_needs(short_run):
    _, forecasts, backtested = short_run

    assert list(forecasts.columns) == same_rows.FORECAST_COLUMNS
    assert set(forecasts["model"]) == {"signals_supply", *BENCHMARKS}
    theirs = backtested[backtested["model"] == "own_history"].set_index(KEYS)[["base_month", "outcome_month"]]
    mine = forecasts[forecasts["model"] == "own_history"].set_index(KEYS)[["base_month", "outcome_month"]]
    pd.testing.assert_frame_equal(mine.sort_index(), theirs.sort_index())


def test_under_120_same_rows_rows_gives_nan_not_an_error(shift_cache, registry):
    """Soon after the index starts there are too few rows with it: no forecast, and a row of NaN."""
    forecasts = same_rows_forecasts(shift_cache, registry, targets=["target_a"], last_origin=T("2011-06-30"))

    assert len(forecasts) > 0
    assert forecasts["forecast"].isna().all()
    check = same_rows_check(attach_outcomes(forecasts, shift_cache))
    assert len(check) == len(HORIZONS) * len(QUANTILES) * len(BENCHMARKS)
    assert set(check["n_origins"]) == {0}
    assert check[["skill", "dm_p", "skill_ex_2021_22"]].isna().all().all()


def test_a_target_the_backtest_drops_has_no_rows(shift_cache, registry):
    forecasts = same_rows_forecasts(shift_cache, registry, last_origin=FIRST_ORIGIN)

    assert set(forecasts["target"]) == {"target_a"}  # target_b is not in this cache


def hand_forecasts(origins, forecasts, outcome=1.0, horizon=3, quantile=0.5):
    """Forecast rows with outcomes: `forecasts` maps a model to its forecast at each of `origins`."""
    rows = []
    for model, values in forecasts.items():
        for origin, value in zip(origins, values, strict=True):
            base = T(origin).to_period("M").to_timestamp() - pd.DateOffset(months=1)
            rows.append(
                {
                    "target": "t",
                    "family": "property",
                    "horizon": horizon,
                    "quantile": quantile,
                    "model": model,
                    "origin": T(origin),
                    "base_month": base,
                    "outcome_month": base + pd.DateOffset(months=horizon),
                    "forecast": value,
                    "outcome": outcome,
                }
            )
    return pd.DataFrame(rows)


def test_skill_is_scored_where_the_index_model_and_the_benchmark_both_forecast():
    origins = ["2015-01-31", "2015-02-28", "2015-03-31", "2015-04-30"]
    forecasts = hand_forecasts(
        origins,
        {
            "signals_supply": [np.nan, 1.5, 0.0, 2.0],
            "own_history": [9.0, 3.0, 2.0, np.nan],
            "signals": [np.nan, 1.5, 0.0, 2.0],
            "unconditional": [1.0, 1.0, 1.0, 1.0],
        },
    )

    check = same_rows_check(forecasts)

    own = one(check, 3, 0.5, "own_history", "t")
    mine = pinball([1.0, 1.0], [1.5, 0.0], 0.5).mean()
    assert own["n_origins"] == 2 and own["n_windows"] == 0
    assert own["skill"] == pytest.approx(1 - mine / pinball([1.0, 1.0], [3.0, 2.0], 0.5).mean())
    assert one(check, 3, 0.5, "signals", "t")["skill"] == pytest.approx(0.0)
    assert one(check, 3, 0.5, "signals", "t")["n_origins"] == 3
    assert np.isnan(one(check, 3, 0.5, "unconditional", "t")["skill"])  # a benchmark with no loss at all


def test_skill_without_2021_22_leaves_out_the_windows_that_touch_it():
    origins = ["2020-09-30", "2020-10-31", "2020-11-30", "2023-01-31", "2023-02-28"]
    # horizon 3: bases 2020-08, 2020-09, 2020-10, 2022-12, 2023-01. The third window ends in 2021-01 and the
    # fourth is 2023-01 to 2023-03, so only the third touches 2021-22.
    forecasts = hand_forecasts(
        origins,
        {
            "signals_supply": [2.0, 2.0, 9.0, 2.0, 2.0],
            "own_history": [3.0, 3.0, 1.0, 3.0, 3.0],
            "signals": [3.0, 3.0, 1.0, 3.0, 3.0],
            "unconditional": [3.0, 3.0, 1.0, 3.0, 3.0],
        },
    )

    row = one(same_rows_check(forecasts), 3, 0.5, "own_history", "t")

    assert row["n_origins"] == 5 and row["n_origins_ex_2021_22"] == 4
    assert row["skill_ex_2021_22"] == pytest.approx(0.5)
    assert row["skill"] == pytest.approx(1 - (4 * 0.5 + 4.0) / (4 * 1.0 + 0.0))


def test_dm_p_is_the_scorecards_test(shift_check, shift_forecasts, shift_cache):
    """One-sided, small when the index model's loss is the lower one: the same function on the same losses."""
    scored = attach_outcomes(shift_forecasts, shift_cache)
    scored = scored[(scored["horizon"] == 12) & (scored["quantile"] == 0.9)].dropna(subset=["forecast", "outcome"])
    wide = scored.assign(loss=pinball(scored["outcome"], scored["forecast"], 0.9)).pivot(
        index="origin", columns="model", values="loss"
    )
    both = wide[["signals_supply", "unconditional"]].dropna()

    row = one(shift_check, 12, 0.9, "unconditional")

    assert row["n_origins"] == len(both)
    assert row["dm_p"] == pytest.approx(dm_test(both["signals_supply"], both["unconditional"], 12))
    assert 0 <= row["dm_p"] <= 1


def test_published_skill_comes_from_the_scorecard_and_is_missing_for_signals(shift_check):
    assert shift_check.loc[shift_check["benchmark"] == "signals", "published_skill"].isna().all()
    assert shift_check.loc[shift_check["benchmark"] == "own_history", "published_skill"].notna().all()
