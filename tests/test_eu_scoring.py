from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from tail_scorecard import scoring as core
from tail_scorecard.eu_growth import scoring
from tail_scorecard.eu_growth.scoring import (
    COVID,
    GFC,
    LABEL_QUANTILE,
    LABELLED,
    SAMPLES,
    SIZE_LIMIT,
    SIZE_REPS,
    SIZE_SEED,
    by_country,
    compare,
    origin_losses,
    passes,
    scorecard,
    simulate_size,
)
from tail_scorecard.eu_growth.verdict import LABELS

NAN = float("nan")
QUANTILES = (0.10, 0.25, 0.50)
HORIZONS = (4, 12)
# The standard deviation of each model's forecast error: the smaller, the lower its loss.
NOISE = {
    "unconditional": 1.2,
    "own_history": 1.0,
    "stress": 0.8,
    "bank_credit": 0.5,
    "total_credit": 0.1,
    "garch": 0.9,
}
N_PAIRS = 16  # each of six models against three benchmarks, less the three against themselves, plus one


def synthetic_forecasts(countries=12, origins=100, horizons=HORIZONS, noise=None, seed=0) -> pd.DataFrame:
    """Forecasts with outcomes in the backtest's format, from 2000Q1: every number made up.

    The origin of a row is a quarter end, its base quarter the quarter before, so the window of a forecast
    `horizon` quarters ahead is the origin's quarter and the `horizon - 1` after it. Outcomes are standard normal;
    a model's forecast is the true quantile plus its own error.
    """
    noise = NOISE if noise is None else noise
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


def forecasts_where_model_wins_in_every_country(countries, origins) -> pd.DataFrame:
    return synthetic_forecasts(countries, origins, horizons=(4,), noise={"total_credit": 0.0, "bank_credit": 1.0})


@pytest.fixture(scope="module")
def forecasts():
    return synthetic_forecasts()


@pytest.fixture(scope="module")
def scored(forecasts):
    return scorecard(forecasts)


def test_the_constants_are_those_of_the_rules():
    assert LABELLED == (("bank_credit", "stress"), ("total_credit", "stress"), ("total_credit", "bank_credit"))
    assert LABEL_QUANTILE == 0.10
    assert (COVID, GFC) == (("2020Q1", "2021Q4"), ("2008Q1", "2013Q4"))
    assert SAMPLES == ("full", "ex_2020_21", "ex_2008_13")
    assert (SIZE_LIMIT, SIZE_REPS, SIZE_SEED) == (0.12, 2000, 20261230)


# origin_losses


def _rows(origin, model, values, outcomes, quantile=0.10):
    return [
        {
            "country": country,
            "horizon": 4,
            "quantile": quantile,
            "model": model,
            "origin": pd.Timestamp(origin),
            "forecast": forecast,
            "outcome": outcomes[country],
        }
        for country, forecast in values.items()
    ]


def test_origin_losses_average_the_countries_both_models_forecast_and_that_have_an_outcome():
    first, second, third = "2010-03-31", "2010-06-30", "2010-09-30"
    outcomes = {"x": 0.0, "y": 3.0, "z": 1.0}
    later = {"x": NAN, "y": 0.0}
    frame = pd.DataFrame(
        _rows(first, "m", {"x": 1.0, "y": 2.0, "z": NAN}, outcomes)
        + _rows(first, "b", {"x": 0.0, "y": 2.0, "z": 5.0}, outcomes)
        + _rows(first, "other", {"x": 9.0, "y": 9.0, "z": 9.0}, outcomes)
        + _rows(first, "m", {"x": 7.0, "y": 7.0, "z": 7.0}, outcomes, quantile=0.25)
        + _rows(second, "m", {"x": 1.0, "y": 0.0}, later)
        + _rows(second, "b", {"x": 1.0, "y": 1.0}, later)
        + _rows(third, "m", {"x": 1.0}, {"x": 1.0})  # the benchmark has no forecast at this origin
    )
    losses = origin_losses(frame, "m", "b", 0.10)
    expected = pd.DataFrame(
        {"model": [0.5, 0.0], "benchmark": [0.05, 0.9], "n_countries": [2, 1]},
        index=pd.DatetimeIndex([first, second], name="origin"),
    )
    pd.testing.assert_frame_equal(losses, expected, check_dtype=False)


def test_origin_losses_of_a_model_that_is_absent_are_empty():
    losses = origin_losses(synthetic_forecasts(3, 5, horizons=(4,)), "no_such_model", "stress", 0.10)
    assert losses.empty and list(losses.columns) == ["model", "benchmark", "n_countries"]


def test_origin_losses_refuse_two_horizons_at_once():
    with pytest.raises(ValueError, match="horizon"):
        origin_losses(synthetic_forecasts(3, 5), "total_credit", "stress", 0.10)


# compare


def test_countries_are_averaged_before_the_test():
    f = forecasts_where_model_wins_in_every_country(countries=12, origins=80)
    assert compare(origin_losses(f, "total_credit", "bank_credit", 0.10), 4)["n_origins"] == 80  # not 960


def test_compare_is_the_package_test_on_the_one_series_per_origin():
    rng = np.random.default_rng(1)
    losses = pd.DataFrame(
        {
            "model": rng.uniform(0.1, 1.0, 50),
            "benchmark": rng.uniform(0.2, 1.2, 50),
            "n_countries": [10] * 20 + [13] * 30,
        }
    )
    result = compare(losses, 12)
    assert set(result) == {"skill", "statistic", "p", "n_origins", "n_windows", "n_countries"}
    assert result["skill"] == pytest.approx(1 - losses["model"].mean() / losses["benchmark"].mean())
    assert result["statistic"] == core.t_statistic((losses["model"] - losses["benchmark"]).to_numpy(), 12)
    assert result["p"] == core.dm_test(losses["model"], losses["benchmark"], 12)
    assert (result["n_origins"], result["n_windows"], result["n_countries"]) == (50, 4, 13)


def test_a_model_with_lower_losses_has_a_negative_statistic_and_a_small_p():
    f = forecasts_where_model_wins_in_every_country(countries=12, origins=80)
    won = compare(origin_losses(f, "total_credit", "bank_credit", 0.10), 4)
    lost = compare(origin_losses(f, "bank_credit", "total_credit", 0.10), 4)
    assert won["skill"] > 0 and won["statistic"] < 0 and won["p"] < 0.01
    assert lost["skill"] < 0 and lost["statistic"] == pytest.approx(-won["statistic"]) and lost["p"] > 0.99


def test_compare_with_no_origin_is_missing_not_an_error():
    empty = pd.DataFrame({"model": [], "benchmark": [], "n_countries": []})
    result = compare(empty, 4)
    assert (result["n_origins"], result["n_windows"]) == (0, 0)
    assert all(np.isnan(result[key]) for key in ("skill", "statistic", "p", "n_countries"))


# simulate_size and passes


def test_size_simulation_is_repeatable_and_bounded():
    a, b = simulate_size(120, 12, 14, reps=300), simulate_size(120, 12, 14, reps=300)
    assert a == b and 0.02 < a[0] < 0.60 and a[1] < 0


def test_size_simulation_depends_on_the_seed_and_on_every_dimension():
    base = simulate_size(60, 4, 10, reps=200)
    assert simulate_size(60, 4, 10, reps=200, seed=1) != base
    assert simulate_size(61, 4, 10, reps=200) != base
    assert simulate_size(60, 5, 10, reps=200) != base
    assert simulate_size(60, 4, 11, reps=200) != base


def test_the_rate_and_the_critical_value_describe_the_same_simulated_statistics():
    # The 10th percentile of Student's t with 119 degrees of freedom is -1.289: p < 0.10 means a statistic below
    # it. So the test rejects more than one time in ten exactly when the simulated 10th percentile is below it.
    for horizon in (4, 12):
        rate, critical = simulate_size(120, horizon, 14, reps=300)
        assert (rate > 0.10) == (critical < -1.289)


def test_size_simulation_without_enough_origins_is_missing():
    assert all(np.isnan(value) for value in simulate_size(1, 4, 10, reps=10))
    assert all(np.isnan(value) for value in simulate_size(0, 4, 10, reps=10))


@pytest.mark.parametrize("n_origins", [2, 25, 29])
def test_size_simulation_under_the_origins_the_p_value_needs_is_missing_not_a_rate_of_zero(n_origins):
    # scoring.dm_test gives no p-value under 30 pairs: a rejection rate would count every missing one as kept.
    assert n_origins < core.MIN_DM_PAIRS
    assert all(np.isnan(value) for value in simulate_size(n_origins, 12, 12, reps=20))


def test_size_simulation_at_the_fewest_origins_with_a_p_value_is_measured():
    rate, critical = simulate_size(core.MIN_DM_PAIRS, 12, 12, reps=50)
    assert 0 < rate < 1 and critical < 0


def test_the_simulated_critical_value_is_used_when_the_test_over_rejects():
    assert passes(statistic=-1.5, p=0.07, rate=0.20, critical=-1.9) is False
    assert passes(statistic=-1.5, p=0.07, rate=0.10, critical=-1.9) is True


def test_passes_at_the_edges():
    assert passes(statistic=-2.5, p=0.20, rate=0.20, critical=-1.9) is True  # the p-value is not consulted
    assert passes(statistic=-1.9, p=0.01, rate=0.20, critical=-1.9) is False  # strictly below the critical value
    assert passes(statistic=-1.5, p=0.10, rate=0.10, critical=-1.9) is False  # strictly below 0.10
    assert passes(statistic=-1.5, p=0.07, rate=SIZE_LIMIT, critical=-1.9) is True  # at the limit the p-value rules
    assert passes(statistic=-2.5, p=0.07, rate=0.1201, critical=-1.9) is True
    assert passes(statistic=-1.5, p=0.07, rate=0.1201, critical=-1.9) is False


@pytest.mark.parametrize(
    "arguments",
    [
        {"statistic": NAN, "p": 0.01, "rate": 0.10, "critical": -1.9},
        {"statistic": -3.0, "p": NAN, "rate": 0.10, "critical": -1.9},
        {"statistic": -3.0, "p": 0.01, "rate": NAN, "critical": -1.9},
        {"statistic": -3.0, "p": 0.01, "rate": 0.20, "critical": NAN},
        {"statistic": -3.0, "p": 0.01, "rate": 0.10, "critical": NAN},
        {"statistic": -3.0, "p": NAN, "rate": 0.20, "critical": -1.9},
    ],
)
def test_passes_is_false_when_anything_is_missing(arguments):
    assert passes(**arguments) is False


# scorecard


def test_only_six_rows_carry_a_label(scored):
    card, _ = scored
    assert card["label"].notna().sum() == 6


def test_the_six_labelled_rows_are_the_labelled_comparisons_at_the_label_quantile_in_the_full_sample(scored):
    card, _ = scored
    labelled = card[card["label"].notna()]
    assert set(labelled["quantile"]) == {LABEL_QUANTILE} and set(labelled["sample"]) == {"full"}
    found = set(zip(labelled["horizon"], labelled["model"], labelled["benchmark"], strict=True))
    assert found == {(horizon, model, benchmark) for horizon in HORIZONS for model, benchmark in LABELLED}
    assert set(labelled["label"]) <= set(LABELS)


def test_scorecard_has_one_row_per_horizon_quantile_comparison_and_sample(scored):
    card, _ = scored
    assert list(card.columns) == [
        "horizon",
        "quantile",
        "model",
        "benchmark",
        "sample",
        "n_origins",
        "n_windows",
        "n_countries",
        "skill",
        "statistic",
        "p",
        "label",
    ]
    assert len(card) == len(HORIZONS) * len(QUANTILES) * N_PAIRS * len(SAMPLES)
    assert not card.duplicated(["horizon", "quantile", "model", "benchmark", "sample"]).any()
    pairs = set(zip(card["model"], card["benchmark"], strict=True))
    assert set(LABELLED) <= pairs and ("stress", "own_history") in pairs and ("garch", "unconditional") in pairs
    assert not (card["model"] == card["benchmark"]).any()
    assert set(card["benchmark"]) == {"stress", "own_history", "unconditional", "bank_credit"}
    assert set(card["sample"]) == set(SAMPLES)


def test_scorecard_rows_are_compare_on_the_origin_losses(forecasts, scored):
    card, _ = scored
    one_horizon = forecasts[forecasts["horizon"] == 12]
    expected = compare(origin_losses(one_horizon, "garch", "own_history", 0.25), 12)
    row = card[
        (card["horizon"] == 12)
        & (card["quantile"] == 0.25)
        & (card["model"] == "garch")
        & (card["benchmark"] == "own_history")
        & (card["sample"] == "full")
    ].iloc[0]
    for key, value in expected.items():
        assert row[key] == pytest.approx(value)


def test_the_reduced_samples_leave_out_the_windows_that_touch_an_episode(scored):
    # Origins are the quarter ends of 2000Q1 to 2024Q4 and a window is the origin's quarter and the next
    # horizon - 1. At 4 quarters the origins of 2019Q2 to 2021Q4 (11) touch 2020Q1 to 2021Q4 and those of 2007Q2
    # to 2013Q4 (27) touch 2008Q1 to 2013Q4; at 12 quarters, 2017Q2 to 2021Q4 (19) and 2005Q2 to 2013Q4 (35).
    card, _ = scored
    counts = card.groupby(["horizon", "sample"])["n_origins"].unique().apply(list).to_dict()
    assert counts == {
        (4, "full"): [100],
        (4, "ex_2020_21"): [89],
        (4, "ex_2008_13"): [73],
        (12, "full"): [100],
        (12, "ex_2020_21"): [81],
        (12, "ex_2008_13"): [65],
    }
    assert (card["n_windows"] == card["n_origins"] // card["horizon"]).all()
    assert (card["n_countries"] == 12).all()


def test_the_window_is_counted_from_the_base_quarter_not_from_the_origin():
    # Origin 31 March 2019, 4 quarters ahead. With GDP known to 2018Q4 the window is 2019Q1 to 2019Q4 and does
    # not touch 2020Q1; counted from the origin's quarter it would be 2019Q2 to 2020Q1 and would.
    rows = pd.DataFrame(
        {
            "origin": [pd.Timestamp("2019-03-31")] * 2,
            "base_quarter": [pd.Timestamp("2018-10-01"), pd.Timestamp("2019-01-01")],
            "outcome_quarter": [pd.Timestamp("2019-10-01"), pd.Timestamp("2020-01-01")],
        }
    )
    assert scoring._in_sample(rows, "ex_2020_21").tolist() == [True, False]
    assert scoring._in_sample(rows, "ex_2008_13").tolist() == [True, True]
    assert scoring._in_sample(rows, "full").tolist() == [True, True]


def test_forecasts_are_left_out_country_by_country_before_the_average_is_taken():
    # Two countries; the GDP of c02 is known a quarter later, so its base quarter is a quarter earlier at every
    # origin. The windows of c01 touch 2020Q1 to 2021Q4 at the origins of 2019Q2 to 2021Q4, those of c02 at
    # 2019Q3 to 2022Q1: at 2019Q2 only c02 is kept, at 2022Q1 only c01, and the ten origins between have no one.
    f = synthetic_forecasts(countries=2, origins=100, horizons=(4,))
    behind = f["country"] == "c02"
    for column in ("base_quarter", "outcome_quarter"):
        f.loc[behind, column] = f.loc[behind, column] - pd.DateOffset(months=3)
    card, _ = scorecard(f)
    counts = card.groupby("sample")["n_origins"].unique().apply(list).to_dict()
    assert counts["full"] == [100] and counts["ex_2020_21"] == [90]

    kept = f[scoring._in_sample(f, "ex_2020_21")]
    losses = origin_losses(kept, "total_credit", "stress", 0.10)
    quarters = pd.PeriodIndex(losses.index, freq="Q").astype(str)
    n_countries = dict(zip(quarters, losses["n_countries"], strict=True))
    assert (n_countries["2019Q1"], n_countries["2019Q2"], n_countries["2022Q1"], n_countries["2022Q2"]) == (2, 1, 1, 2)
    assert "2019Q3" not in n_countries and "2021Q4" not in n_countries
    one = f[(f["origin"] == pd.Timestamp("2019-06-30")) & (f["country"] == "c02")]
    alone = origin_losses(one, "total_credit", "stress", 0.10)
    pd.testing.assert_frame_equal(losses.loc[[pd.Timestamp("2019-06-30")]], alone)


def test_a_model_that_is_clearly_better_is_labelled_as_beating(scored):
    card, _ = scored
    labels = card[card["label"].notna()].set_index(["horizon", "model", "benchmark"])["label"]
    for horizon in HORIZONS:
        assert labels[(horizon, "total_credit", "stress")] == "beats"
        assert labels[(horizon, "total_credit", "bank_credit")] == "beats"


def test_test_size_table_has_one_row_per_labelled_comparison(scored):
    card, size = scored
    assert list(size.columns) == [
        "horizon",
        "quantile",
        "model",
        "benchmark",
        "n_origins",
        "n_countries",
        "reps",
        "seed",
        "rejection_rate",
        "critical_value",
        "rule",
    ]
    assert len(size) == 6
    found = set(zip(size["horizon"], size["model"], size["benchmark"], strict=True))
    assert found == {(horizon, model, benchmark) for horizon in HORIZONS for model, benchmark in LABELLED}
    assert set(size["quantile"]) == {LABEL_QUANTILE}
    assert set(size["reps"]) == {SIZE_REPS} and set(size["seed"]) == {SIZE_SEED}
    assert set(size["n_origins"]) == {100} and set(size["n_countries"]) == {12}
    for row in size.itertuples():
        assert (row.rejection_rate, row.critical_value) == simulate_size(100, row.horizon, 12)
        over = row.rejection_rate > SIZE_LIMIT
        assert row.rule == ("statistic < critical_value" if over else "p < 0.10")


def _labels(card):
    return card[card["label"].notna()].set_index(["horizon", "model", "benchmark"])["label"]


def test_the_label_follows_the_rule_the_measured_size_selects(forecasts, monkeypatch):
    calls = []

    def measured(rate, critical):
        def fake(n_origins, horizon, n_countries):
            calls.append((n_origins, horizon, n_countries))
            return rate, critical

        return fake

    # The test over-rejects and no statistic is below the critical value: nothing passes, whatever p is.
    monkeypatch.setattr(scoring, "simulate_size", measured(0.20, -1e9))
    card, size = scorecard(forecasts)
    assert set(_labels(card)) == {"does not beat"}
    assert set(size["rule"]) == {"statistic < critical_value"}
    assert sorted(calls) == sorted([(100, 4, 12)] * 3 + [(100, 12, 12)] * 3)

    # The test does not over-reject: the p-value decides, and the critical value is not consulted.
    monkeypatch.setattr(scoring, "simulate_size", measured(0.05, -1e9))
    card, size = scorecard(forecasts)
    assert set(_labels(card)) == {"beats"}
    assert set(size["rule"]) == {"p < 0.10"}

    # Numbers are the same whichever rule applies.
    numbers = ["n_origins", "n_windows", "n_countries", "skill", "statistic", "p"]
    monkeypatch.setattr(scoring, "simulate_size", measured(0.20, 1e9))
    other, _ = scorecard(forecasts)
    pd.testing.assert_frame_equal(card[numbers], other[numbers])


def test_the_label_names_the_episode_without_which_skill_is_not_positive(monkeypatch):
    # total_credit is far better than stress only in the windows that touch 2008Q1 to 2013Q4; elsewhere it is worse.
    monkeypatch.setattr(scoring, "simulate_size", lambda n_origins, horizon, n_countries: (0.05, -1.3))
    f = synthetic_forecasts(countries=6, origins=100, horizons=(4,), noise={"stress": 0.5, "total_credit": 0.5})
    quarter = pd.PeriodIndex(f["origin"], freq="Q")
    in_episode = (quarter >= pd.Period("2007Q2", freq="Q")) & (quarter <= pd.Period("2013Q4", freq="Q"))
    exact = NormalDist().inv_cdf(0.10)
    is_total, is_stress = f["model"] == "total_credit", f["model"] == "stress"
    f.loc[is_total & in_episode & (f["quantile"] == 0.10), "forecast"] = exact
    f.loc[is_stress & in_episode & (f["quantile"] == 0.10), "forecast"] = exact + 5.0
    f.loc[is_total & ~in_episode & (f["quantile"] == 0.10), "forecast"] = exact + 0.4
    f.loc[is_stress & ~in_episode & (f["quantile"] == 0.10), "forecast"] = exact
    card, _ = scorecard(f)
    rows = card[(card["model"] == "total_credit") & (card["benchmark"] == "stress") & (card["quantile"] == 0.10)]
    skill = rows.set_index("sample")["skill"]
    assert skill["full"] > 0 and skill["ex_2020_21"] > 0 and skill["ex_2008_13"] < 0
    assert rows.set_index("sample")["label"]["full"] == "beats only with 2008-13"


def test_the_median_number_of_countries_is_rounded_down_for_the_simulation(monkeypatch):
    calls = []

    def fake(n_origins, horizon, n_countries):
        calls.append((n_origins, horizon, n_countries))
        return 0.05, -1.3

    monkeypatch.setattr(scoring, "simulate_size", fake)
    f = synthetic_forecasts(countries=6, origins=40, horizons=(4,))
    late = (f["country"] == "c06") & (f["origin"] < f["origin"].unique()[20])  # five countries at half the origins
    card, size = scorecard(f[~late])
    assert set(calls) == {(40, 4, 5)}
    assert set(size["n_countries"]) == {5}
    assert set(card.loc[card["sample"] == "full", "n_countries"]) == {5.5}


def test_a_labelled_comparison_that_cannot_be_scored_does_not_beat():
    f = synthetic_forecasts(countries=4, origins=40, horizons=(4,))
    card, size = scorecard(f[f["model"] != "total_credit"])
    labels = _labels(card)
    assert labels[(4, "total_credit", "stress")] == "does not beat"
    assert labels[(4, "total_credit", "bank_credit")] == "does not beat"
    assert len(size) == 3 and size["rule"].tolist().count("no test") == 2


# by_country


def test_by_country_is_numbers_only(forecasts):
    table = by_country(forecasts)
    assert list(table.columns) == ["country", "horizon", "quantile", "model", "benchmark", "n_origins", "skill"]
    assert len(table) == 12 * len(HORIZONS) * len(QUANTILES) * N_PAIRS
    assert not table.duplicated(["country", "horizon", "quantile", "model", "benchmark"]).any()
    assert table[["n_origins", "skill"]].dtypes.map(pd.api.types.is_numeric_dtype).all()
    assert (table["n_origins"] == 100).all()


def test_by_country_skill_is_one_less_the_ratio_of_the_country_mean_losses(forecasts):
    table = by_country(forecasts)
    mine = forecasts[(forecasts["country"] == "c03") & (forecasts["horizon"] == 4) & (forecasts["quantile"] == 0.10)]
    loss = {
        model: core.pinball(rows["outcome"], rows["forecast"], 0.10).mean() for model, rows in mine.groupby("model")
    }
    row = table[
        (table["country"] == "c03")
        & (table["horizon"] == 4)
        & (table["quantile"] == 0.10)
        & (table["model"] == "bank_credit")
        & (table["benchmark"] == "stress")
    ].iloc[0]
    assert row["skill"] == pytest.approx(1 - loss["bank_credit"] / loss["stress"])


# too few origins for a p-value


def test_a_labelled_comparison_with_too_few_origins_for_a_p_value_has_no_test_and_does_not_beat():
    card, size = scorecard(forecasts_where_model_wins_in_every_country(countries=12, origins=29))
    row = size.set_index(["model", "benchmark"]).loc[("total_credit", "bank_credit")]
    assert row["n_origins"] == 29 and row["n_countries"] == 12
    assert np.isnan(row["rejection_rate"]) and np.isnan(row["critical_value"])
    assert row["rule"] == "no test"
    full = card[
        (card["model"] == "total_credit")
        & (card["benchmark"] == "bank_credit")
        & (card["sample"] == "full")
        & np.isclose(card["quantile"], LABEL_QUANTILE)
    ]
    assert full["skill"].item() > 0 and np.isnan(full["p"].item())
    assert _labels(card)[(4, "total_credit", "bank_credit")] == "does not beat"


# origins whose outcome is not known yet


def test_an_origin_with_no_known_outcome_is_not_counted_anywhere():
    """40 origins forecast at 12 quarters, the last 12 with no outcome yet: 28 origins, and so no test."""
    forecasts = synthetic_forecasts(
        countries=14, origins=40, horizons=(12,), noise={"total_credit": 0.0, "bank_credit": 1.0}
    )
    last_twelve = forecasts["origin"].isin(sorted(forecasts["origin"].unique())[-12:])
    forecasts.loc[last_twelve, "outcome"] = np.nan
    assert forecasts.dropna(subset=["forecast"])["origin"].nunique() == 40
    losses = origin_losses(forecasts, "total_credit", "bank_credit", LABEL_QUANTILE)
    assert len(losses) == 28
    compared = compare(losses, 12)
    assert compared["n_origins"] == 28 and compared["n_windows"] == 2 and np.isnan(compared["p"])
    card, size = scorecard(forecasts)
    row = size.set_index(["model", "benchmark"]).loc[("total_credit", "bank_credit")]
    assert row["n_origins"] == 28 and row["n_countries"] == 14
    assert np.isnan(row["rejection_rate"]) and np.isnan(row["critical_value"]) and row["rule"] == "no test"
    pair = (card["model"] == "total_credit") & (card["benchmark"] == "bank_credit")
    assert (card.loc[pair & (card["sample"] == "full"), "n_origins"] == 28).all()
    assert _labels(card)[(12, "total_credit", "bank_credit")] == "does not beat"
    # counted as the file's Sample section counts origins, there would be a test: 40 is not under the limit
    assert not np.isnan(simulate_size(40, 12, 14, reps=50)[0])
