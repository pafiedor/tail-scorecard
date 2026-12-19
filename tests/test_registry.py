from tail_scorecard.registry import check_series, load_registry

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
