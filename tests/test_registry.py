import pandas as pd
import pytest

from tail_scorecard import registry
from tail_scorecard.registry import COLUMNS, check_series, load_registry

GOOD = {
    "title": "Producer Price Index by Commodity: Special Indexes: Construction Materials",
    "frequency": "Monthly",
    "seasonal_adjustment": "Not Seasonally Adjusted",
    "observation_start": "1947-01-01",
}


def _row(key="ppi_construction_materials"):
    reg = load_registry()
    return reg.loc[reg["key"] == key].iloc[0]


def test_registry_has_six_targets_in_two_families():
    reg = load_registry()
    targets = reg[reg["role"] == "target"]
    assert len(targets) == 6
    assert targets["family"].value_counts().to_dict() == {"property": 3, "casualty": 3}
    assert reg["key"].is_unique


def test_registry_reads_empty_cells_as_empty_strings():
    reg = load_registry()
    gscpi = reg.loc[reg["key"] == "gscpi"].iloc[0]
    assert gscpi["code"] == ""
    assert gscpi["title_must_contain"] == ""
    assert gscpi["family"] == ""
    assert (reg["pub_lag_months"] == 1).all()


def test_check_passes_when_title_and_frequency_match():
    assert check_series(_row(), GOOD) == []


def test_check_names_a_wrong_title():
    problems = check_series(_row(), {**GOOD, "title": "Gross Domestic Product"})
    assert len(problems) == 1
    assert "ppi_construction_materials" in problems[0]
    assert "Construction Materials" in problems[0]


def test_check_names_a_wrong_frequency():
    problems = check_series(_row(), {**GOOD, "frequency": "Quarterly"})
    assert len(problems) == 1
    assert "Monthly" in problems[0]


def test_check_requires_every_title_part_case_insensitively():
    row = _row("ppi_resi_inputs_goods")
    ok = {**GOOD, "title": "PPI: inputs to RESIDENTIAL CONSTRUCTION, goods"}
    assert check_series(row, ok) == []
    missing = check_series(row, {**GOOD, "title": "Inputs to Residential Construction, Services"})
    assert len(missing) == 1
    assert "Goods" in missing[0]


def test_the_default_registry_has_the_fixed_columns_only():
    assert list(load_registry().columns) == COLUMNS


def test_a_named_registry_keeps_its_further_columns(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    header = ["frequency", *COLUMNS, "max_age_months"]
    cells = ["Quarterly", "gdp_xx", "", "target", "GDP", "fred", "X", "", "2", ""]
    (tmp_path / "data" / "other.csv").write_text(f"{','.join(header)}\n{','.join(cells)}\n", encoding="utf-8")
    monkeypatch.setattr(registry, "files", lambda package: tmp_path)

    reg = load_registry("other.csv")

    assert list(reg.columns) == [*COLUMNS, "frequency", "max_age_months"]
    row = reg.iloc[0]
    assert (row["key"], row["pub_lag_months"], row["frequency"], row["max_age_months"]) == (
        "gdp_xx",
        2,
        "Quarterly",
        "",
    )


TODAY = pd.Timestamp("2026-12-30")
QUARTERLY = {
    "title": "t",
    "frequency": "Quarterly, End of Period",
    "units": "Percentage of GDP",
    "seasonal_adjustment": "Not Seasonally Adjusted",
    "observation_end": "2026-07-01",
}


def _quarterly_row(**extra):
    return {"key": "gdp_xx", "code": "X", "title_must_contain": "", "frequency": "Quarterly", **extra}


def test_a_stale_series_is_a_problem():
    row = {"key": "gdp_xx", "code": "X", "title_must_contain": "", "frequency": "Quarterly", "max_age_months": "12"}
    meta = {"title": "t", "frequency": "Quarterly", "observation_end": "2023-10-01"}
    assert any("2023-10-01" in p for p in check_series(row, meta, today=pd.Timestamp("2026-12-30")))


@pytest.mark.parametrize(("observation_end", "problems"), [("2025-12-30", 0), ("2025-12-29", 1), ("", 1)])
def test_a_series_is_stale_when_its_end_is_before_the_limit_or_unknown(observation_end, problems):
    meta = {**QUARTERLY, "observation_end": observation_end}
    assert len(check_series(_quarterly_row(max_age_months="12"), meta, today=TODAY)) == problems


def test_the_age_is_counted_from_the_current_date_by_default():
    now = pd.Timestamp.today()
    row = _quarterly_row(max_age_months="12")
    recent = {**QUARTERLY, "observation_end": f"{now - pd.DateOffset(months=6):%Y-%m-%d}"}
    old = {**QUARTERLY, "observation_end": f"{now - pd.DateOffset(months=18):%Y-%m-%d}"}
    assert check_series(row, recent) == []
    assert len(check_series(row, old)) == 1


def test_the_frequency_of_the_row_replaces_the_expected_one():
    assert check_series(_quarterly_row(), QUARTERLY) == []
    problems = check_series(_quarterly_row(), {**QUARTERLY, "frequency": "Monthly"})
    assert len(problems) == 1
    assert "'Quarterly'" in problems[0]


@pytest.mark.parametrize(
    ("column", "field", "good", "bad"),
    [
        ("units_must_contain", "units", "percentage of gdp", "Chained"),
        ("seasonal_adjustment_must_contain", "seasonal_adjustment", "Not Seasonally", "Annual Rate"),
    ],
)
def test_units_and_adjustment_are_checked_when_the_row_asks(column, field, good, bad):
    assert check_series(_quarterly_row(**{column: good}), QUARTERLY) == []
    problems = check_series(_quarterly_row(**{column: bad}), QUARTERLY)
    assert len(problems) == 1
    assert "gdp_xx" in problems[0]
    assert repr(bad) in problems[0]
    assert repr(QUARTERLY[field]) in problems[0]


def test_empty_further_columns_check_nothing_and_leave_the_monthly_default():
    row = _quarterly_row(frequency="", units_must_contain="", seasonal_adjustment_must_contain="", max_age_months="")
    assert check_series(row, {"title": "t", "frequency": "Monthly", "observation_end": "1990-01-01"}, today=TODAY) == []
    assert "'Monthly'" in check_series(row, QUARTERLY, today=TODAY)[0]


def _adjustment_problems(wanted, adjustment):
    row = _quarterly_row(seasonal_adjustment_must_contain=wanted)
    return check_series(row, {**QUARTERLY, "seasonal_adjustment": adjustment})


def test_an_adjusted_series_is_not_found_in_one_that_is_not_adjusted():
    problems = _adjustment_problems("Seasonally Adjusted", "Not Seasonally Adjusted")
    assert len(problems) == 1
    assert "gdp_xx (X): seasonal adjustment 'Not Seasonally Adjusted' begins with 'Not'" in problems[0]
    assert "'Seasonally Adjusted'" in problems[0].split("begins with 'Not'")[1]


@pytest.mark.parametrize(
    ("wanted", "adjustment", "problems"),
    [
        ("Seasonally Adjusted", "Seasonally Adjusted", 0),
        ("Seasonally Adjusted", "Seasonally Adjusted Annual Rate", 0),
        ("seasonally adjusted", "Seasonally Adjusted Annual Rate", 0),
        ("Not Seasonally Adjusted", "Not Seasonally Adjusted", 0),
        ("not seasonally", "Not Seasonally Adjusted", 0),
        ("Seasonally Adjusted", "not seasonally adjusted", 1),
        ("seasonally adjusted", "NOT SEASONALLY ADJUSTED", 1),
        ("Seasonally Adjusted; Annual Rate", "Not Seasonally Adjusted Annual Rate", 1),
        ("Not Seasonally Adjusted", "Seasonally Adjusted", 1),  # still a contains check
        ("Seasonally Adjusted", "Notionally Seasonally Adjusted", 0),  # "Not " is a word, not four letters
        ("Seasonally Adjusted", "Not\tSeasonally Adjusted", 1),  # a word, whatever follows it
        ("Seasonally Adjusted", "Not-Seasonally Adjusted", 1),
        ("Seasonally Adjusted", "Not", 1),
        ("Notional; Seasonally Adjusted", "Not Seasonally Adjusted (notional)", 1),  # "Notional" does not ask for "Not"
        ("NOT seasonally", "Not Seasonally Adjusted", 0),
        ("Seasonally Adjusted", "", 1),
    ],
)
def test_the_adjustment_is_contained_and_a_negation_must_be_asked_for(wanted, adjustment, problems):
    assert len(_adjustment_problems(wanted, adjustment)) == problems


def test_units_are_still_a_plain_contains_check():
    row = _quarterly_row(units_must_contain="Seasonally Adjusted")
    assert check_series(row, {**QUARTERLY, "units": "Not Seasonally Adjusted"}) == []


def test_a_registry_without_some_fixed_columns_keeps_those_it_has_first(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    header = ["country", "key", "role", "panel", "source", "code", "title_must_contain", "pub_lag_months"]
    (tmp_path / "data" / "panel.csv").write_text(f"{','.join(header)}\n", encoding="utf-8")
    monkeypatch.setattr(registry, "files", lambda package: tmp_path)

    reg = load_registry("panel.csv")

    assert reg.empty
    assert list(reg.columns) == [
        "key",
        "role",
        "source",
        "code",
        "title_must_contain",
        "pub_lag_months",
        "country",
        "panel",
    ]
