import numpy as np
import pandas as pd
import pytest

from tail_scorecard import scoring
from tail_scorecard.scoring import (
    coverage_test,
    dm_test,
    nw_variance,
    pinball,
    scorecard,
    t_statistic,
    touches,
    touches_episode,
)

COLUMNS = [
    "target",
    "family",
    "horizon",
    "quantile",
    "model",
    "sample",
    "n_origins",
    "n_windows",
    "n_missing",
    "n_reordered",
    "exceedances",
    "hit_rate",
    "coverage_p",
    "pinball",
    "skill_vs_unconditional",
    "skill_vs_own_history",
    "dm_p_vs_unconditional",
    "dm_p_vs_own_history",
    "share_vintage",
]
TAU = 0.9
HORIZON = 3


def overlapping(rng: np.random.Generator, n: int, horizon: int) -> np.ndarray:
    """`n` forecast errors over `horizon`-month windows that overlap: moving sums of monthly shocks."""
    return np.convolve(rng.standard_normal(n + horizon - 1), np.ones(horizon), mode="valid")


def table(forecasts: dict[str, list[float]], outcomes: list[float], first_base: str) -> pd.DataFrame:
    """A forecasts-with-outcomes table: one target, one horizon, one quantile, consecutive base months."""
    bases = pd.date_range(first_base, periods=len(outcomes), freq="MS")
    frames = []
    for model, values in forecasts.items():
        frames.append(
            pd.DataFrame(
                {
                    "target": "target_a",
                    "family": "property",
                    "horizon": HORIZON,
                    "quantile": TAU,
                    "model": model,
                    "origin": (bases + pd.DateOffset(months=1)) + pd.offsets.MonthEnd(0),
                    "base_month": bases,
                    "outcome_month": bases + pd.DateOffset(months=HORIZON),
                    "forecast": values,
                    "reordered": False,
                    "mode": "vintage",
                    "n_train": 240,
                    "outcome": outcomes,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def row(card: pd.DataFrame, model: str, sample: str = "full") -> pd.Series:
    found = card[(card["model"] == model) & (card["sample"] == sample)]
    assert len(found) == 1
    return found.iloc[0]


def test_pinball_by_hand():
    np.testing.assert_allclose(pinball(np.array([1.0, 3.0]), 2.0, 0.9), [0.1, 0.9])


def test_nw_variance_with_no_lags_is_the_variance():
    assert nw_variance(np.array([1.0, -1.0, 1.0, -1.0]), 0) == pytest.approx(1.0)


def test_nw_variance_with_one_lag_by_hand():
    # autocovariances 1 and -3/4; Bartlett weight 1/2 on the first lag: 1 + 2 * (1/2) * (-3/4)
    assert nw_variance(np.array([1.0, -1.0, 1.0, -1.0]), 1) == pytest.approx(0.25)


def test_dm_has_close_to_nominal_size():
    rng = np.random.default_rng(7)
    p_values = []
    for _ in range(400):
        outcome = overlapping(rng, 300, 12)
        loss_model = pinball(outcome, overlapping(rng, 300, 12), 0.5)
        loss_bench = pinball(outcome, overlapping(rng, 300, 12), 0.5)
        p_values.append(dm_test(loss_model, loss_bench, 12))
    assert 0.04 < np.mean(np.array(p_values) < 0.10) < 0.18


def test_dm_detects_a_better_model():
    rng = np.random.default_rng(11)
    loss_bench = 1.0 + np.abs(rng.standard_normal(300))
    loss_model = loss_bench - 0.2 + 0.5 * rng.standard_normal(300)
    assert dm_test(loss_model, loss_bench, 1) < 0.05


def test_dm_does_not_favour_a_worse_model():
    rng = np.random.default_rng(11)
    loss_bench = 1.0 + np.abs(rng.standard_normal(300))
    loss_model = loss_bench + 0.2 + 0.5 * rng.standard_normal(300)
    assert dm_test(loss_model, loss_bench, 1) > 0.95


def test_dm_is_nan_under_30_pairs():
    rng = np.random.default_rng(3)
    assert np.isnan(dm_test(rng.standard_normal(29), rng.standard_normal(29), 1))
    assert not np.isnan(dm_test(rng.standard_normal(30), rng.standard_normal(30), 1))


def test_dm_is_nan_when_the_variance_is_not_positive():
    loss_bench = np.arange(1.0, 41.0)
    assert np.isnan(dm_test(loss_bench - 0.25, loss_bench, 1))  # the difference is exactly constant


def test_coverage_of_a_correct_quantile_is_not_rejected():
    y = np.random.default_rng(5).uniform(size=2000)
    hit_rate, p_value = coverage_test(y, 0.9, 0.9, 1)
    assert abs(hit_rate - 0.10) < 0.02
    assert p_value > 0.05


def test_coverage_of_a_wrong_quantile_is_rejected():
    y = np.random.default_rng(5).uniform(size=2000)
    hit_rate, p_value = coverage_test(y, 0.7, 0.9, 1)
    assert hit_rate == pytest.approx(0.30, abs=0.03)
    assert p_value < 0.01


def test_coverage_p_is_nan_when_nothing_exceeds():
    hit_rate, p_value = coverage_test(np.zeros(50), 1.0, 0.9, 1)
    assert hit_rate == 0.0
    assert np.isnan(p_value)


def test_scorecard_reports_both_samples_and_counts_missing():
    # base months 2020-06 to 2020-11, outcomes three months on: the last two windows reach into 2021
    forecasts = {
        "unconditional": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        "signals": [1.5, np.nan, 1.5, 1.5, 1.5, 1.5],
    }
    card = scorecard(table(forecasts, [0.0, 2.0, 1.2, 0.0, 2.0, 0.0], "2020-06-01"))

    assert list(card.columns) == COLUMNS
    assert len(card) == 4
    assert set(card["sample"]) == {"full", "ex_2021_22"}
    assert (card["target"] == "target_a").all() and (card["family"] == "property").all()

    full, ex = row(card, "signals"), row(card, "signals", "ex_2021_22")
    assert full["n_missing"] == 1 and ex["n_missing"] == 1
    assert full["n_origins"] == 5
    assert ex["n_origins"] == 3
    assert row(card, "unconditional")["n_origins"] == 6
    assert row(card, "unconditional", "ex_2021_22")["n_origins"] == 4
    assert row(card, "unconditional")["n_missing"] == 0

    # signals, full sample: outcomes 0, 1.2, 0, 2, 0 against 1.5
    assert full["n_windows"] == 5 // HORIZON
    assert full["exceedances"] == 1
    assert full["hit_rate"] == pytest.approx(1 / 5)
    assert full["pinball"] == pytest.approx((0.15 + 0.03 + 0.15 + 0.45 + 0.15) / 5)
    assert full["share_vintage"] == 1.0
    assert full["n_reordered"] == 0
    assert np.isnan(full["dm_p_vs_unconditional"])  # under 30 pairs


def test_scorecard_leaves_out_exactly_the_windows_that_touch_2021_22():
    # base 2020-09: window 2020-10 to 2020-12, kept. Base 2020-10: window ends 2021-01, dropped.
    early = scorecard(table({"unconditional": [1.0, 1.0]}, [0.0, 0.0], "2020-09-01"))
    assert row(early, "unconditional", "ex_2021_22")["n_origins"] == 1
    # base 2022-11: window starts 2022-12, dropped. Base 2022-12: window 2023-01 to 2023-03, kept.
    late = scorecard(table({"unconditional": [1.0, 1.0]}, [0.0, 0.0], "2022-11-01"))
    assert row(late, "unconditional", "ex_2021_22")["n_origins"] == 1
    assert row(late, "unconditional")["n_origins"] == 2


def test_scorecard_does_not_score_unpublished_outcomes():
    forecasts = {"unconditional": [1.0, 1.0, np.nan, np.nan]}
    data = table(forecasts, [0.0, 2.0, 0.0, np.nan], "2010-01-01")
    data.loc[[0, 3], "mode"] = "lagged"
    data.loc[[1, 3], "reordered"] = True
    full = row(scorecard(data), "unconditional")
    assert full["n_origins"] == 2
    assert full["n_missing"] == 2  # every NaN forecast, with an outcome or not
    assert full["n_reordered"] == 1  # among the scored rows
    assert full["exceedances"] == 1
    assert full["hit_rate"] == pytest.approx(0.5)
    assert full["share_vintage"] == pytest.approx(0.5)
    assert full["pinball"] == pytest.approx((0.1 + 0.9) / 2)


def test_skill_is_one_minus_the_loss_ratio():
    # losses at tau 0.9: unconditional 0.1, 0.9, 0.1, 0.9; own_history 0.2, 0.0, 0.2, 0.0;
    # signals 0.05, missing, 0.05, 0.45
    forecasts = {
        "unconditional": [1.0, 1.0, 1.0, 1.0],
        "own_history": [2.0, 2.0, 2.0, 2.0],
        "signals": [0.5, np.nan, 0.5, 1.5],
    }
    card = scorecard(table(forecasts, [0.0, 2.0, 0.0, 2.0], "2010-01-01"))

    own = row(card, "own_history")
    assert own["pinball"] == pytest.approx(0.1)
    assert own["skill_vs_unconditional"] == pytest.approx(1 - 0.1 / 0.5)
    assert np.isnan(own["skill_vs_own_history"])
    assert np.isnan(own["dm_p_vs_own_history"])

    # only the three origins where signals has a forecast count, for the benchmark too
    signals = row(card, "signals")
    assert signals["skill_vs_unconditional"] == pytest.approx(1 - (0.55 / 3) / (1.1 / 3))
    assert signals["skill_vs_own_history"] == pytest.approx(1 - (0.55 / 3) / (0.4 / 3))

    unconditional = row(card, "unconditional")
    assert np.isnan(unconditional["skill_vs_unconditional"])
    assert unconditional["skill_vs_own_history"] == pytest.approx(1 - 0.5 / 0.1)


def test_skill_is_nan_when_the_benchmark_loss_is_zero_or_absent():
    forecasts = {"unconditional": [1.0, 1.0], "signals": [0.5, 0.5]}
    card = scorecard(table(forecasts, [1.0, 1.0], "2010-01-01"))
    signals = row(card, "signals")
    assert np.isnan(signals["skill_vs_unconditional"])  # the benchmark's loss is zero
    assert np.isnan(signals["skill_vs_own_history"])  # no own_history rows at all


def test_scorecard_tests_the_loss_difference_on_long_samples():
    rng = np.random.default_rng(13)
    outcomes = list(rng.standard_normal(60))
    forecasts = {"unconditional": [3.0] * 60, "signals": [1.3] * 60}
    signals = row(scorecard(table(forecasts, outcomes, "2000-01-01")), "signals")
    assert signals["skill_vs_unconditional"] > 0
    assert signals["dm_p_vs_unconditional"] < 0.05
    assert 0 <= signals["coverage_p"] <= 1


def test_dm_p_values_of_the_two_orderings_sum_to_one():
    rng = np.random.default_rng(11)
    a, b = rng.normal(size=60) ** 2, rng.normal(size=60) ** 2
    for horizon in (1, 3):
        low, high = sorted([dm_test(a, b, horizon), dm_test(b, a, horizon)])
        assert 0 < low < 0.5 < high < 1
        assert low + high == pytest.approx(1.0, abs=1e-12)


def test_coverage_p_with_two_origins_is_the_cauchy_tail():
    # Two origins, one exceedance, horizon 1: mean 0.5, variance 0.25, correction 0.5, so the statistic is
    # (0.5 - 0.1) / sqrt(0.25 / 2) * sqrt(0.5) = 0.8, on one degree of freedom, where Student's t is the
    # Cauchy distribution with upper tail 0.5 - arctan(t) / pi.
    hit_rate, p = coverage_test([1.0, 0.0], [0.5, 0.5], 0.9, 1)
    assert hit_rate == 0.5
    assert p == pytest.approx(2 * (0.5 - np.arctan(0.8) / np.pi), abs=1e-12)


def test_t_statistic_is_the_mean_over_its_corrected_standard_error():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    # one step ahead: variance 1.25 over 4 observations, correction (4 + 1 - 2) / 4
    expected = (2.5 - 2.0) / np.sqrt(1.25 / 4) * np.sqrt(3 / 4)
    assert t_statistic(x, 1, 2.0) == pytest.approx(expected)
    assert t_statistic(x, 1) == pytest.approx(5 * expected)
    assert np.isnan(t_statistic(np.ones(4), 1))
    assert scoring._t_statistic is t_statistic


def test_touches_counts_an_overlap_at_either_end():
    first = pd.PeriodIndex(["2019Q2", "2022Q1", "2017Q1"], freq="Q")
    last = pd.PeriodIndex(["2020Q1", "2023Q4", "2019Q4"], freq="Q")
    assert touches(first, last, pd.Period("2020Q1"), pd.Period("2021Q4")).tolist() == [True, False, False]


def test_touches_counts_the_last_period_and_a_window_around_the_episode():
    first = pd.PeriodIndex(["2021Q4", "2019Q1"], freq="Q")
    last = pd.PeriodIndex(["2022Q3", "2023Q1"], freq="Q")
    result = touches(first, last, pd.Period("2020Q1"), pd.Period("2021Q4"))
    assert isinstance(result, np.ndarray)
    assert result.tolist() == [True, True]


def test_touches_episode_leaves_out_the_base_month_and_keeps_the_index():
    rows = pd.DataFrame(
        {
            "base_month": pd.to_datetime(["2020-11-01", "2020-12-01", "2022-11-01", "2022-12-01"]),
            "outcome_month": pd.to_datetime(["2020-12-01", "2021-01-01", "2023-02-01", "2023-03-01"]),
        },
        index=[7, 3, 5, 1],
    )
    expected = pd.Series([False, True, True, False], index=[7, 3, 5, 1])
    pd.testing.assert_series_equal(touches_episode(rows), expected)
