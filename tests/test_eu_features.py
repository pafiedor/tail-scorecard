import eu_synthetic
import numpy as np
import pandas as pd
import pytest

from tail_scorecard.eu_growth.features import (
    FEATURE_COLUMNS,
    MAX_CARRY_QUARTERS,
    features,
    growth,
    quarterly_mean,
    same_rows,
    training_rows,
)
from tail_scorecard.realtime import known_at, latest
from tail_scorecard.sources import COLUMNS

QUARTERS = pd.date_range("2000-01-01", periods=40, freq="QS")


def one_country():
    """GDP, monthly stress, bank ratio and total ratio of one synthetic country, latest vintage."""
    cache = eu_synthetic.make_cache(countries=1)
    return tuple(latest(cache[f"{role}_c01"]) for role in ("gdp", "stress", "bank", "total"))


def others(gdp):
    """Monthly stress and the two ratios over the quarters of `gdp`; each ratio rises by a constant a quarter."""
    months = pd.date_range(gdp.index[0], periods=3 * len(gdp), freq="MS")
    steps = np.arange(len(gdp))
    return (
        pd.Series(np.arange(len(months), dtype=float), index=months),
        pd.Series(80 + 0.5 * steps, index=gdp.index),
        pd.Series(120 + 1.0 * steps, index=gdp.index),
    )


def steady_gdp(quarters=QUARTERS):
    return pd.Series(100 * 1.005 ** np.arange(len(quarters)), index=quarters)


def panel(rows, start="1990-01-01"):
    index = pd.date_range(start, periods=rows, freq="QS")
    return pd.DataFrame(1.0, index=index, columns=[*FEATURE_COLUMNS, "y"])


def panels_with_one_short_country_and_gaps():
    long, gaps, short = panel(80), panel(80), panel(70)
    gaps.iloc[3, 2] = np.nan
    gaps.iloc[10, 5] = np.nan
    short.iloc[:11, 4] = np.nan  # 59 complete rows
    return {"long": long, "gaps": gaps, "short": short, "just": panel(60)}


def test_growth_is_annualised_and_missing_where_a_quarter_is_missing():
    gdp = steady_gdp().drop(QUARTERS[10])
    gdp[QUARTERS[20]] = np.nan
    one, four = growth(gdp, 1), growth(gdp, 4)
    assert one.index.equals(QUARTERS)
    assert np.flatnonzero(one.isna()).tolist() == [0, 10, 11, 20, 21]
    assert np.flatnonzero(four.isna()).tolist() == [0, 1, 2, 3, 10, 14, 20, 24]
    assert np.allclose(one.dropna(), 400 * np.log(1.005))
    assert np.allclose(four.dropna(), 400 * np.log(1.005))


def test_features_do_not_change_when_a_vintage_is_rebased():
    gdp, stress, bank, total = one_country()
    pd.testing.assert_frame_equal(features(gdp, stress, bank, total), features(gdp * 1.1, stress, bank, total))


def test_stress_needs_all_three_months():
    monthly = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=pd.date_range("2000-01-01", periods=5, freq="MS"))
    assert quarterly_mean(monthly).tolist()[:1] == [2.0] and np.isnan(quarterly_mean(monthly).iloc[1])


def test_a_quarter_with_a_missing_or_absent_month_has_no_mean():
    monthly = pd.Series(np.arange(12.0), index=pd.date_range("2000-01-01", periods=12, freq="MS"))
    monthly.iloc[4] = np.nan
    monthly = monthly.drop(monthly.index[[0, 6, 7, 8]])
    means = quarterly_mean(monthly)
    assert means.index.tolist() == QUARTERS[:4].tolist()
    assert means.isna().tolist() == [True, True, True, False] and means.iloc[3] == 10.0


def test_features_of_a_steady_country():
    gdp = steady_gdp()
    feats = features(gdp, *others(gdp))
    assert list(feats.columns) == FEATURE_COLUMNS and feats.index.equals(QUARTERS)
    assert np.allclose(feats["stress"], 3 * np.arange(40) + 1)
    assert feats["bank8"].iloc[:8].isna().all() and np.allclose(feats["bank8"].iloc[8:], 4.0)
    assert feats["total8"].iloc[:8].isna().all() and np.allclose(feats["total8"].iloc[8:], 8.0)
    assert np.allclose(feats["growth4"].iloc[4:], feats["growth1"].iloc[4:])


def test_stress_and_credit_are_carried_two_quarters_and_growth_never():
    gdp = steady_gdp()
    stress, bank, total = others(gdp)
    bank = bank + 0.01 * np.arange(40) ** 2  # so that every quarter's change differs
    full = features(gdp, stress, bank, total)
    short = features(gdp.drop(QUARTERS[37]), stress.iloc[: 3 * 35 + 2], bank.iloc[:36], total.iloc[:35])
    assert MAX_CARRY_QUARTERS == 2
    for column, last in (("stress", 34), ("bank8", 35), ("total8", 34)):
        assert np.allclose(short[column].iloc[8 : last + 1], full[column].iloc[8 : last + 1])
        assert (short[column].iloc[last + 1 : last + 3] == full[column].iloc[last]).all()
        assert short[column].iloc[last + 3 :].isna().all()
    assert np.flatnonzero(short["growth1"].isna()).tolist() == [0, 37, 38]


def test_a_missing_ratio_is_not_filled_before_the_change_is_taken():
    gdp = steady_gdp()
    stress, bank, total = others(gdp)
    bank = bank + 0.01 * np.arange(40) ** 2
    full = features(gdp, stress, bank, total)["bank8"]
    bank.iloc[20] = np.nan
    gap = features(gdp, stress, bank, total)["bank8"]
    # quarter 20 has no change of its own, and neither has 28; each takes the change of the quarter before
    assert gap.iloc[20] == full.iloc[19] and gap.iloc[28] == full.iloc[27]
    rest = np.setdiff1d(np.arange(8, 40), [20, 28])
    assert np.allclose(gap.iloc[rest], full.iloc[rest])


def test_predictors_that_start_before_gdp_are_used_from_its_first_quarter():
    gdp = steady_gdp()
    stress, bank, total = others(gdp)
    feats = features(gdp.iloc[12:], stress, bank, total)
    assert feats.index.equals(QUARTERS[12:])
    assert feats[["stress", "bank8", "total8"]].notna().all().all()


@pytest.mark.parametrize("nothing", [pd.Series(dtype=float, index=pd.DatetimeIndex([])), None])
def test_an_input_with_no_values_gives_missing_features(nothing):
    gdp = steady_gdp()
    nothing = pd.Series(np.nan, index=QUARTERS) if nothing is None else nothing
    feats = features(gdp, nothing, nothing, nothing)
    assert feats.index.equals(QUARTERS)
    assert feats[["stress", "bank8", "total8"]].isna().all().all()
    assert feats["growth1"].iloc[1:].notna().all()


def test_no_gdp_gives_no_rows():
    nothing = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    feats = features(nothing, *others(steady_gdp()))
    assert feats.empty and list(feats.columns) == FEATURE_COLUMNS
    rows = training_rows(nothing, feats, 4)
    assert rows.empty and list(rows.columns) == [*FEATURE_COLUMNS, "y"]


def test_y_is_average_annualised_growth():
    gdp = pd.Series(100 * 1.005 ** np.arange(40), index=pd.date_range("2000-01-01", periods=40, freq="QS"))
    assert training_rows(gdp, features(gdp, *others(gdp)), 12)["y"].iloc[0] == pytest.approx(400 * np.log(1.005))


def test_y_runs_from_the_row_s_quarter_to_the_horizon():
    gdp, stress, bank, total = one_country()
    feats = features(gdp, stress, bank, total)
    rows = training_rows(gdp, feats, 4)
    assert list(rows.columns) == [*FEATURE_COLUMNS, "y"]
    assert rows.index.equals(gdp.index[:-4])
    assert rows["y"].iloc[50] == pytest.approx(100 * np.log(gdp.iloc[54] / gdp.iloc[50]))
    pd.testing.assert_frame_equal(rows[FEATURE_COLUMNS], feats.iloc[:-4], check_freq=False)


def test_same_rows_keeps_only_complete_rows_and_long_enough_countries():
    stacked = same_rows(panels_with_one_short_country_and_gaps())
    assert stacked[FEATURE_COLUMNS + ["y"]].notna().all().all()
    assert "short" not in set(stacked["country"]) and stacked.groupby("country").size().min() >= 60


def test_same_rows_counts_and_keeps_each_row_s_quarter():
    panels = panels_with_one_short_country_and_gaps()
    stacked = same_rows(panels)
    assert stacked.groupby("country").size().to_dict() == {"long": 80, "gaps": 78, "just": 60}
    quarters = stacked.index[stacked["country"] == "gaps"]
    assert quarters.equals(panels["gaps"].index.delete([3, 10]))
    assert "short" in set(same_rows(panels, min_rows=59)["country"])


def test_same_rows_with_no_country_is_empty_with_its_columns():
    for panels in ({}, {"short": panel(59)}):
        stacked = same_rows(panels)
        assert stacked.empty and set(stacked.columns) == {"country", *FEATURE_COLUMNS, "y"}


# The synthetic panel that Tasks 4 to 8 share.


def test_synthetic_cache_matches_its_registry_and_the_cache_format():
    cache, registry = eu_synthetic.make_cache(), eu_synthetic.make_registry()
    assert list(registry.columns) == eu_synthetic.REGISTRY_COLUMNS
    assert set(cache) == set(registry["key"]) and len(cache) == 48
    assert registry.groupby("country")["panel"].first().value_counts().to_dict() == {"main": 10, "extra": 2}
    for frame in cache.values():
        assert list(frame.columns) == COLUMNS and frame["value"].notna().all()
        assert frame.dtypes.astype(str).tolist() == ["datetime64[ns]", "float64", "datetime64[ns]", "datetime64[ns]"]
        assert (frame["realtime_end"] >= frame["realtime_start"]).all()


def test_synthetic_cache_is_repeatable_and_depends_on_the_seed():
    one, two, other = (eu_synthetic.make_cache(countries=2, seed=seed) for seed in (0, 0, 1))
    pd.testing.assert_frame_equal(one["gdp_c02"], two["gdp_c02"])
    assert not np.allclose(one["gdp_c02"]["value"], other["gdp_c02"]["value"])


def test_synthetic_lags_agree_with_the_release_dates():
    cache = eu_synthetic.make_cache(countries=1)
    lags = eu_synthetic.make_registry(countries=1).set_index("key")["pub_lag_months"]
    origin = pd.Timestamp("2005-06-30")
    for key, last, mode in (
        ("gdp_c01", "2005-01-01", "vintage"),
        ("bank_c01", "2004-10-01", "vintage"),
        ("total_c01", "2004-10-01", "vintage"),
        ("stress_c01", "2005-05-01", "lagged"),
    ):
        series, used = known_at(cache[key], origin, lags[key])
        assert (series.index[-1], used) == (pd.Timestamp(last), mode)
        cutoff = (origin.to_period("M") - lags[key]).to_timestamp()
        full = latest(cache[key]).index
        assert full[full <= cutoff][-1] == series.index[-1]


def test_synthetic_gdp_is_rebased_between_vintages_but_never_within_one():
    frame = eu_synthetic.make_cache(countries=1)["gdp_c01"]
    assert (frame.groupby("obs_date").size() == 2).all()
    rebased = frame.loc[frame["obs_date"] == eu_synthetic.START, "realtime_start"].max()
    before, _ = known_at(frame, rebased - np.timedelta64(1, "D"), 4)
    after, _ = known_at(frame, rebased, 4)
    ratio = (after / before).dropna()
    assert len(ratio) == len(before) and np.allclose(ratio, eu_synthetic.REBASING, rtol=0.01)
    assert np.allclose(growth(before, 4).dropna(), growth(after, 4).reindex(before.index).dropna(), atol=1.0)


def test_synthetic_credit_growth_and_stress_lower_the_tail_of_growth():
    cache = eu_synthetic.make_cache()
    panels = {}
    for country in eu_synthetic.make_registry()["country"].unique():
        gdp, *rest = (latest(cache[f"{role}_{country}"]) for role in ("gdp", "stress", "bank", "total"))
        panels[country] = training_rows(gdp, features(gdp, *rest), 4)
    rows = same_rows(panels)
    assert rows["country"].nunique() == 12
    for column in ("stress", "total8"):
        third = pd.qcut(rows[column], 3, labels=False)
        low, high = rows.loc[third == 0, "y"], rows.loc[third == 2, "y"]
        fall = {q: low.quantile(q) - high.quantile(q) for q in (0.1, 0.9)}
        assert fall[0.1] > 1.0 and fall[0.1] > fall[0.9]
    assert not np.allclose(rows["bank8"], rows["total8"])
