from pathlib import Path

import pytest

from tail_scorecard import scoring as core
from tail_scorecard.eu_growth import backtest, features, models, scoring
from tail_scorecard.eu_growth.verdict import LABELS, verdict

NAN = float("nan")
RULES = Path(__file__).parents[1] / "docs" / "READING-RULES-eu-growth.md"
# the model, the feature it adds to the `stress` model, and the words of the rules file for that feature
LINES = {
    "bank_credit": ("bank8", "bank credit to the private non-financial sector, % of GDP, in points"),
    "total_credit": ("total8", "the same change for credit from all lenders"),
}


@pytest.mark.parametrize(
    "args, words",
    [
        ((True, 0.2, 0.1, 0.1), "beats"),
        ((True, 0.2, 0.1, -0.1), "beats only with 2008-13"),
        ((True, 0.2, -0.1, 0.1), "beats only with 2020-21"),
        ((True, 0.2, -0.1, NAN), "beats only with both episodes"),
        ((False, 0.2, 0.1, 0.1), "does not beat"),
        ((True, -0.1, 0.1, 0.1), "does not beat"),
    ],
)
def test_verdict(args, words):
    assert verdict(*args) == words


@pytest.mark.parametrize(
    "args, words",
    [
        ((True, 0.0, 0.1, 0.1), "does not beat"),  # skill must be above zero, not at it
        ((True, NAN, 0.1, 0.1), "does not beat"),
        ((False, 0.2, -0.1, -0.1), "does not beat"),
        ((True, 0.2, 0.0, 0.1), "beats only with 2020-21"),  # zero is not positive
        ((True, 0.2, 0.1, 0.0), "beats only with 2008-13"),
        ((True, 0.2, NAN, 0.1), "beats only with 2020-21"),  # a missing skill is not positive
        ((True, 0.2, 0.1, NAN), "beats only with 2008-13"),
        ((True, 0.2, -0.1, -0.1), "beats only with both episodes"),
    ],
)
def test_verdict_at_the_edges(args, words):
    assert verdict(*args) == words


def test_every_label_is_one_of_the_five():
    assert LABELS == (
        "beats",
        "beats only with 2008-13",
        "beats only with 2020-21",
        "beats only with both episodes",
        "does not beat",
    )
    for passes_full in (True, False):
        for skill_full in (0.2, -0.2, NAN):
            for skill_a in (0.1, -0.1, NAN):
                for skill_b in (0.1, -0.1, NAN):
                    assert verdict(passes_full, skill_full, skill_a, skill_b) in LABELS


def test_the_rules_file_names_what_the_code_uses():
    rules = RULES.read_text(encoding="utf-8")
    for label in LABELS:
        assert f'- "{label}": ' in rules
    for model, benchmark in scoring.LABELLED:
        assert f"`{model}` against `{benchmark}`" in rules
    for sample, (first, last) in scoring.EPISODES.items():
        assert f"`{sample}`: without the forecasts whose window touches {first} to {last}" in rules
    assert f"`SIZE_REPS` = {scoring.SIZE_REPS} " in rules
    assert f"`SIZE_SEED` = {scoring.SIZE_SEED} " in rules
    assert f"`SIZE_LIMIT` = {scoring.SIZE_LIMIT}." in rules
    assert "at the 0.10 quantile only" in rules and scoring.LABEL_QUANTILE == 0.10
    assert "before any backtest of this\napplication on real data" in rules
    assert f"With fewer than {core.MIN_DM_PAIRS} origins in the full sample the test has no p-value" in rules
    for rule in (scoring.RULE_NONE, scoring.RULE_P, scoring.RULE_CRITICAL):
        assert f"`{rule}`" in rules
    last_line = rules.rstrip("\n").rsplit("\n", 1)[-1]
    assert last_line == "`tail_scorecard.eu_growth.verdict.verdict` and `scoring.passes` implement them."


def test_the_rules_file_says_what_is_forecast_and_what_the_three_models_are():
    rules = RULES.read_text(encoding="utf-8")
    labelled, forecast, sample, rest = rules.split("\n## ")[1:5]
    assert labelled.startswith("What is labelled\n")
    assert forecast.startswith("What is forecast, and by which models\n")
    assert sample.startswith("Sample\n")
    assert rest.startswith("Scoring\n")
    flat = " ".join(forecast.split())
    assert "average annualised growth of real GDP over the next h quarters" in flat
    assert "400/h times the log change" in flat
    first, second = backtest.HORIZONS
    assert f"h is {first} and {second}" in flat
    assert "pooled quantile regressions with country fixed effects" in flat
    assert "fitted on the same rows" in flat
    items = flat.split(" - ")
    lines = {name: [item for item in items if item.startswith(f"`{name}`: ")] for name in ("stress", *LINES)}
    assert all(len(found) == 1 for found in lines.values())
    assert "last 4 quarters and over the last quarter" in lines["stress"][0]
    assert "financial stress index, averaged over the quarter" in lines["stress"][0]
    for name, (column, words) in LINES.items():
        assert models.MODEL_COLUMNS[name] == (*models.MODEL_COLUMNS["stress"], column)
        assert lines[name][0].startswith(f"`{name}`: the `stress` model plus ")
        assert words in lines[name][0]
    assert models.MODEL_COLUMNS["stress"] == ("growth4", "growth1", "stress")
    assert f"the {features.CREDIT_CHANGE_QUARTERS}-quarter change in bank credit" in lines["bank_credit"][0]
    assert {model for pair in scoring.LABELLED for model in pair} == set(lines)
    assert max(len(line) for line in rules.splitlines()) < 120


def test_the_rules_file_says_where_a_forecast_starts_and_where_it_ends():
    rules = RULES.read_text(encoding="utf-8")
    sections = {part.split("\n", 1)[0]: " ".join(part.split()) for part in rules.split("\n## ")[1:]}
    forecast, scored = sections["What is forecast, and by which models"], sections["Scoring"]
    assert "The base quarter of a country at an origin is the last quarter of its GDP known at the origin" in forecast
    assert "it can differ between countries at one origin" in forecast
    assert "The outcome quarter is h quarters after the base quarter" in forecast
    assert "counted from the base quarter, not from the origin" in forecast
    assert "400/h times the log change of real GDP from the base quarter to the outcome quarter" in forecast
    # the window of the samples is counted from the same quarter, and forecasts are left out one by one
    assert "The window of a forecast is the quarters after its base quarter up to and including its outcome" in scored
    assert "the origin 31 March 2019" in scored and "known to 2018Q4" in scored
    assert "has the window 2019Q1 to 2019Q4" in scored
    assert "country by country, before the average across countries is taken" in scored


def test_the_rules_file_states_the_sample():
    rules = RULES.read_text(encoding="utf-8")
    sections = {part.split("\n", 1)[0]: " ".join(part.split()) for part in rules.split("\n## ")[1:]}
    sample = sections["Sample"]
    assert "The member states of the European Union and the United Kingdom for which all four inputs exist" in sample
    assert "real GDP, bank credit, total credit and the financial stress index" in sample
    assert backtest.ROLES == ("gdp", "bank", "total", "stress")
    assert "Ireland and Luxembourg are left out by rule" in sample
    assert "Origins are quarter ends" in sample
    first = f"at least {backtest.MIN_COUNTRIES} countries each have {backtest.MIN_ROWS} training rows"
    assert f"For each horizon, the first origin is the first quarter end at which {first}" in sample
    assert (backtest.MIN_COUNTRIES, backtest.MIN_ROWS) == (10, 60)
    assert "every later quarter end is an origin of that horizon" in sample
    assert "every predictor of every model is present, and so is the growth of GDP over the h quarters" in sample
    forecast_when = (
        f"A country is forecast at an origin only when it has {backtest.MIN_ROWS} training rows there and every "
        "predictor of every model is known for its base quarter"
    )
    assert forecast_when in sample
    assert f"carried forward at most {features.MAX_CARRY_QUARTERS} quarters" in sample
    assert f"A country with fewer than {backtest.MIN_ROWS} training rows at an origin is not in the rows" in sample
    assert features.FEATURE_COLUMNS == ["growth4", "growth1", "stress", "bank8", "total8"]


def _sections() -> dict[str, str]:
    rules = RULES.read_text(encoding="utf-8")
    return {part.split("\n", 1)[0]: " ".join(part.split()) for part in rules.split("\n## ")[1:]}


def test_the_rules_file_says_which_origins_are_counted():
    scored = _sections()["Scoring"]
    counted = (
        "The origins of a comparison in a sample are those with at least one country for which both have a "
        "forecast and the outcome is known"
    )
    assert counted in scored
    assert "An origin whose outcome is not known yet for any country is not one of them" in scored
    limit = f"the limit of {core.MIN_DM_PAIRS} origins and the simulation"
    assert f"Only these are counted: in the skill, the test, the number of windows, {limit}" in scored
    assert "- the number of origins, counted as above;" in RULES.read_text(encoding="utf-8")


def test_the_rules_file_names_the_inputs():
    forecast = _sections()["What is forecast, and by which models"]
    assert "GDP is seasonally adjusted." in forecast
    assert "the country-level index of financial stress of the European Central Bank (CLIFS), which is monthly" in (
        forecast
    )
    assert "Both credit ratios are from the credit statistics of the Bank for International Settlements (BIS)" in (
        forecast
    )
    assert "credit to the private non-financial sector, % of GDP, quarterly" in forecast
    assert "from domestic banks for `bank_credit` and from all sectors for `total_credit`" in forecast


def test_the_rules_file_says_what_known_at_the_origin_means():
    forecast = _sections()["What is forecast, and by which models"]
    assert "A series is known at an origin in one of two ways" in forecast
    assert "on or after the date of the earliest vintage in the archive of the series" in forecast
    assert "the values current on that day, without the observations first published later" in forecast
    assert "the latest, revised values are used, cut off by the publication lag of the series" in forecast
    assert "This second way is not real time" in forecast
    assert "The stress index has no archive and is always read the second way" in forecast
    assert "Each forecast records which way its GDP and its two credit ratios were read" in forecast
    assert backtest.FORECAST_COLUMNS.count("gdp_mode") == backtest.FORECAST_COLUMNS.count("credit_mode") == 1
