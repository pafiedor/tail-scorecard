import numpy as np
import pandas as pd
import pytest

from tail_scorecard.eu_growth.comovement import COLUMNS, PERIODS, credit_comovement


def measures(first: str, bank, total) -> pd.DataFrame:
    quarters = pd.period_range(first, periods=len(bank), freq="Q").to_timestamp()
    return pd.DataFrame({"bank8": bank, "total8": total}, index=quarters, dtype=float)


def test_the_two_periods_are_1996_to_2013_and_2014_on():
    assert PERIODS == {"1996-2013": ("1996Q1", "2013Q4"), "2014 on": ("2014Q1", None)}
    assert COLUMNS == ["country", "period", "n_quarters", "correlation", "mean_abs_gap"]


def test_one_row_per_country_and_period_in_the_order_given():
    credit = {
        "bb": measures("1990Q1", np.arange(150.0), np.arange(150.0) + 2),
        "aa": measures("1990Q1", np.arange(150.0), -np.arange(150.0)),
    }

    table = credit_comovement(credit)

    assert list(table.columns) == COLUMNS
    assert list(zip(table["country"], table["period"], strict=True)) == [
        ("bb", "1996-2013"),
        ("bb", "2014 on"),
        ("aa", "1996-2013"),
        ("aa", "2014 on"),
    ]
    assert list(table["n_quarters"]) == [72, 54, 72, 54]  # 1990Q1 + 150 quarters ends in 2027Q2
    assert list(table["correlation"]) == pytest.approx([1, 1, -1, -1])
    assert table["mean_abs_gap"].iloc[:2].tolist() == pytest.approx([2, 2])
    # aa: the gap is twice the level, which runs from 24 (1996Q1) to 95 (2013Q4)
    assert table["mean_abs_gap"].iloc[2] == pytest.approx(2 * np.arange(24, 96).mean())


def test_the_numbers_are_those_of_the_quarters_of_the_period_in_which_both_measures_are_there():
    rng = np.random.default_rng(1)
    bank, total = rng.normal(size=40), rng.normal(size=40)
    frame = measures("2010Q1", bank, total)  # 2010Q1 to 2019Q4: 16 quarters in the first period, 24 in the second
    frame.iloc[3, 0] = np.nan  # 2010Q4 has no bank measure
    frame.iloc[20, 1] = np.nan  # 2015Q1 has no total measure

    table = credit_comovement({"c": frame}).set_index("period")

    first = [i for i in range(16) if i != 3]
    second = [i for i in range(16, 40) if i != 20]
    assert table.loc["1996-2013", "n_quarters"] == 15 and table.loc["2014 on", "n_quarters"] == 23
    assert table.loc["1996-2013", "correlation"] == pytest.approx(np.corrcoef(bank[first], total[first])[0, 1])
    assert table.loc["2014 on", "correlation"] == pytest.approx(np.corrcoef(bank[second], total[second])[0, 1])
    assert table.loc["1996-2013", "mean_abs_gap"] == pytest.approx(np.abs(bank[first] - total[first]).mean())
    assert table.loc["2014 on", "mean_abs_gap"] == pytest.approx(np.abs(bank[second] - total[second]).mean())


def test_the_last_quarter_of_2013_is_in_the_first_period_and_the_first_of_2014_in_the_second():
    frame = measures("2013Q3", [1, 2, 4, 8], [1, 3, 4, 9])  # 2013Q3, 2013Q4, 2014Q1, 2014Q2

    table = credit_comovement({"c": frame}).set_index("period")

    assert table["n_quarters"].tolist() == [2, 2]
    assert table["mean_abs_gap"].tolist() == pytest.approx([0.5, 0.5])


def test_a_period_with_fewer_than_three_quarters_or_a_measure_that_does_not_move_has_no_correlation():
    credit = {
        "short": measures("2013Q3", [1, 2, 4, 8], [1, 3, 4, 9]),
        "flat": measures("2000Q1", [5.0] * 20, np.arange(20.0)),
        "none": measures("1980Q1", [1.0, 2.0, 3.0], [1.0, 2.0, 4.0]),
    }

    with np.errstate(all="raise"):  # no warning of a division by zero either
        table = credit_comovement(credit).set_index(["country", "period"])

    assert table.loc[("short", "1996-2013"), "n_quarters"] == 2
    assert np.isnan(table.loc[("short", "1996-2013"), "correlation"])
    assert table.loc[("flat", "1996-2013"), "n_quarters"] == 20
    assert np.isnan(table.loc[("flat", "1996-2013"), "correlation"])
    assert table.loc[("flat", "1996-2013"), "mean_abs_gap"] == pytest.approx(np.abs(5 - np.arange(20.0)).mean())
    assert table.loc[("none", "2014 on"), "n_quarters"] == 0
    assert np.isnan(table.loc[("none", "2014 on"), "mean_abs_gap"])


def test_no_country_gives_an_empty_table_with_the_columns():
    table = credit_comovement({})
    assert table.empty and list(table.columns) == COLUMNS
