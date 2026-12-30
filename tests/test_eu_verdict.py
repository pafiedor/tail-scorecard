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
    labelled, forecast, rest = rules.split("\n## ")[1:4]
    assert labelled.startswith("What is labelled\n")
    assert forecast.startswith("What is forecast, and by which models\n")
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
