from pathlib import Path

import pytest

from tail_scorecard import scoring as core
from tail_scorecard.eu_growth import scoring
from tail_scorecard.eu_growth.verdict import LABELS, verdict

NAN = float("nan")
RULES = Path(__file__).parents[1] / "docs" / "READING-RULES-eu-growth.md"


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
