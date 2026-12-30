import math

import numpy as np
import pandas as pd

from tail_scorecard.us_costs.targets import features, log_change, training_panel

MONTHS = pd.date_range("2000-01-01", periods=48, freq="MS", name="obs_date")
ONE_PER_CENT = 100 * math.log(1.01)


def growing_index(months=MONTHS):
    return pd.Series(100 * 1.01 ** np.arange(len(months)), index=months, name="value")


def flat(value, months=MONTHS):
    return pd.Series(float(value), index=months)


def test_log_change_of_one_per_cent_a_month():
    index = growing_index()
    change = log_change(index, 12)
    assert change.iloc[:12].isna().all()
    assert np.allclose(change.iloc[12:], 12 * ONE_PER_CENT)
    assert round(change.iloc[-1], 3) == 11.940

    feats = features(index, flat(5.0), flat(80.0), None)
    assert list(feats.columns) == ["infl12", "infl3", "unrate", "oil12", "gscpi"]
    assert feats.index.equals(MONTHS)
    assert np.allclose(feats["infl12"].iloc[12:], 12 * ONE_PER_CENT)
    assert np.allclose(feats["infl3"].iloc[3:], 3 * ONE_PER_CENT * 4)
    assert feats["infl3"].iloc[:3].isna().all()
    assert np.allclose(feats["oil12"].iloc[12:], 0.0)
    assert feats["gscpi"].isna().all()


def test_outcome_is_the_change_over_the_next_h_months():
    index = growing_index()
    feats = features(index, flat(5.0), flat(80.0), flat(0.5))
    panel = training_panel(index, feats, 3)
    assert list(panel.columns) == ["infl12", "infl3", "unrate", "oil12", "gscpi", "y"]
    assert panel.index.equals(MONTHS[:-3])
    assert np.allclose(panel["y"], 3 * ONE_PER_CENT)
    # Rows whose features are not yet defined keep NaN there; nothing is filled.
    assert panel["infl12"].iloc[:12].isna().all()
    assert np.allclose(panel["gscpi"], 0.5)


def test_gap_in_a_predictor_is_not_filled_beyond_two_months():
    unrate = pd.Series(np.arange(len(MONTHS), dtype=float), index=MONTHS)
    gap = MONTHS[20:24]
    # Missing months absent from the series, and the same months published as missing: both behave alike.
    for gappy in (unrate.drop(gap), unrate.where(~unrate.index.isin(gap))):
        feats = features(growing_index(), gappy, flat(80.0), None)
        assert feats.loc[gap[0], "unrate"] == 19.0
        assert feats.loc[gap[1], "unrate"] == 19.0
        assert np.isnan(feats.loc[gap[2], "unrate"])
        assert np.isnan(feats.loc[gap[3], "unrate"])
        assert feats.loc[MONTHS[24], "unrate"] == 24.0


def test_predictor_carried_two_months_past_its_last_value_and_oil12_uses_earlier_oil():
    oil_months = pd.date_range("1999-01-01", "2003-12-01", freq="MS")
    oil = pd.Series(80.0 * 1.02 ** np.arange(len(oil_months)), index=oil_months)
    unrate = flat(5.0, MONTHS[:-3])
    feats = features(growing_index(), unrate, oil, None)
    assert feats.index.equals(MONTHS)
    assert feats["unrate"].iloc[-3:-1].tolist() == [5.0, 5.0]
    assert np.isnan(feats["unrate"].iloc[-1])
    # Oil starts a year before the target, so oil12 exists from the target's first month.
    assert np.allclose(feats["oil12"], 100 * 12 * math.log(1.02))


def test_gap_in_the_target_removes_the_rows_that_need_it():
    index = growing_index()
    missing = MONTHS[30]
    gappy = index.drop(missing)
    feats = features(gappy, flat(5.0), flat(80.0), None)
    panel = training_panel(gappy, feats, 3)

    # y at m needs P[m] and P[m + 3]: months 27 and 30 lose their rows, as do the last 3 months.
    expected = MONTHS[:-3].drop([MONTHS[27], MONTHS[30]])
    assert panel.index.equals(expected)
    assert np.allclose(panel["y"], 3 * ONE_PER_CENT)

    # Rows that keep their y but need the missing month as a feature keep NaN; nothing is filled.
    assert np.isnan(panel.loc[MONTHS[33], "infl3"])
    assert np.isnan(panel.loc[MONTHS[42], "infl12"])
    assert np.allclose(panel.loc[MONTHS[31], "infl3"], 3 * ONE_PER_CENT * 4)


def test_predictor_with_no_values_gives_an_all_nan_column():
    # Data known at an early origin can hold no observations of a predictor yet.
    empty = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    all_nan = flat(np.nan)
    for missing in (empty, all_nan):
        feats = features(growing_index(), missing, missing, missing)
        assert feats.index.equals(MONTHS)
        assert np.allclose(feats["infl12"].iloc[12:], 12 * ONE_PER_CENT)
        for column in ("unrate", "oil12", "gscpi"):
            assert feats[column].isna().all()
