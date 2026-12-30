import math

import numpy as np
import pandas as pd

from tail_scorecard.realtime import known_at, lagged, latest

OPEN_END = pd.Timestamp("2262-01-01")
T = pd.Timestamp


def vintage_frame(rows):
    frame = pd.DataFrame(rows, columns=["obs_date", "value", "realtime_start", "realtime_end"])
    frame["value"] = frame["value"].astype(float)
    for column in ("obs_date", "realtime_start", "realtime_end"):
        frame[column] = pd.to_datetime(frame[column]).astype("datetime64[ns]")
    return frame


def example():
    """The two-vintage example of the sources tests, a 2020-02 observation, and earlier rows."""
    return vintage_frame(
        [
            (T("2019-04-01"), 97.0, T("2020-02-14"), OPEN_END),
            (T("2019-05-01"), 98.0, T("2020-02-14"), OPEN_END),
            (T("2019-06-01"), 99.0, T("2020-02-14"), OPEN_END),
            (T("2020-01-01"), 100.0, T("2020-02-14"), T("2020-03-12")),
            (T("2020-01-01"), 101.0, T("2020-03-13"), OPEN_END),
            (T("2020-02-01"), 102.5, T("2020-03-13"), OPEN_END),
        ]
    )


def as_dict(series):
    return {k.strftime("%Y-%m"): v for k, v in series.items()}


def test_before_the_revision_only_the_first_value_is_known():
    series, mode = known_at(example(), T("2020-02-29"), 1)
    assert mode == "vintage"
    assert as_dict(series) == {"2019-04": 97.0, "2019-05": 98.0, "2019-06": 99.0, "2020-01": 100.0}


def test_after_the_revision_the_revised_value_and_the_new_observation_are_known():
    series, mode = known_at(example(), T("2020-03-31"), 1)
    assert mode == "vintage"
    assert as_dict(series) == {"2019-04": 97.0, "2019-05": 98.0, "2019-06": 99.0, "2020-01": 101.0, "2020-02": 102.5}


def test_real_time_range_is_inclusive_at_both_ends():
    assert as_dict(known_at(example(), T("2020-02-14"), 1)[0])["2020-01"] == 100.0
    assert as_dict(known_at(example(), T("2020-03-12"), 1)[0])["2020-01"] == 100.0
    assert as_dict(known_at(example(), T("2020-03-13"), 1)[0])["2020-01"] == 101.0


def test_before_any_vintage_latest_values_are_lagged():
    series, mode = known_at(example(), T("2019-06-30"), 1)
    assert mode == "lagged"
    assert as_dict(series) == {"2019-04": 97.0, "2019-05": 98.0}


def test_lag_is_counted_in_months_from_the_origin_month():
    series, mode = known_at(example(), T("2019-06-30"), 2)
    assert mode == "lagged"
    assert as_dict(series) == {"2019-04": 97.0}


def test_latest_gives_the_current_value_of_every_observation():
    series = latest(example())
    assert series[T("2020-01-01")] == 101.0
    assert as_dict(series) == {"2019-04": 97.0, "2019-05": 98.0, "2019-06": 99.0, "2020-01": 101.0, "2020-02": 102.5}


def test_series_is_indexed_by_obs_date_in_order():
    series, _ = known_at(example(), T("2020-03-31"), 1)
    assert series.index.name == "obs_date"
    assert series.index.is_monotonic_increasing
    assert series.dtype == float


def test_a_value_published_as_missing_stays_missing():
    frame = vintage_frame(
        [
            (T("2020-01-01"), float("nan"), T("2020-02-14"), T("2020-03-12")),
            (T("2020-01-01"), 101.0, T("2020-03-13"), OPEN_END),
        ]
    )
    series, mode = known_at(frame, T("2020-03-01"), 1)
    assert mode == "vintage"
    assert list(series.index) == [T("2020-01-01")]
    assert math.isnan(series.iloc[0])
    assert latest(frame).iloc[0] == 101.0


def days(n):
    return np.timedelta64(int(n), "D")


def random_vintages(rng):
    """Monthly observations, each first published some days after its month and revised a few times."""
    rows = []
    for obs_date in pd.date_range("2000-01-01", periods=60, freq="MS"):
        start = obs_date + pd.offsets.MonthEnd(1) + days(rng.integers(1, 60))
        revisions = int(rng.integers(1, 5))
        for revision in range(revisions):
            end = OPEN_END if revision == revisions - 1 else start + days(rng.integers(1, 400))
            rows.append((obs_date, float(rng.normal(100, 10)), start, end))
            start = end + days(1)
    return vintage_frame(rows)


def test_never_returns_anything_published_after_the_origin():
    rng = np.random.default_rng(20261219)
    frame = random_vintages(rng)
    earliest = frame["realtime_start"].min()
    span = (frame["realtime_start"].max() - earliest).days
    checked = 0
    for _ in range(50):
        origin = earliest + days(rng.integers(0, span + 1))
        series, mode = known_at(frame, origin, 1)
        assert mode == "vintage"
        for obs_date, value in series.items():
            rows = frame[frame["obs_date"] == obs_date]
            assert (rows["realtime_start"] <= origin).any()
            current = rows[(rows["realtime_start"] <= origin) & (rows["realtime_end"] >= origin)]
            assert list(current["value"]) == [value]
            checked += 1
        published = frame.loc[frame["realtime_start"] <= origin, "obs_date"].unique()
        assert set(series.index) == set(published)
    assert checked > 0


def test_lagged_is_the_latest_values_with_the_lag_whatever_the_vintages_cover():
    series = lagged(example(), T("2020-03-31"), 2)  # an origin the vintages cover: `known_at` would read them
    assert as_dict(series) == {"2019-04": 97.0, "2019-05": 98.0, "2019-06": 99.0, "2020-01": 101.0}
    pd.testing.assert_series_equal(lagged(example(), T("2019-06-30"), 1), known_at(example(), T("2019-06-30"), 1)[0])
