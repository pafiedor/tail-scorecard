import pytest

import tail_scorecard.verdict
from tail_scorecard.us_costs.verdict import P_THRESHOLD, verdict


@pytest.mark.parametrize(
    "skill_full,p_full,skill_ex,want",
    [
        (0.05, 0.04, 0.02, "beats"),
        (0.05, 0.04, -0.01, "beats only in 2021-22"),
        (0.05, 0.04, 0.0, "beats only in 2021-22"),
        (0.05, 0.10, 0.02, "does not beat"),
        (-0.01, 0.01, 0.02, "does not beat"),
        (float("nan"), 0.01, 0.02, "does not beat"),
    ],
)
def test_verdict(skill_full, p_full, skill_ex, want):
    assert verdict(skill_full, p_full, skill_ex) == want


def test_the_path_the_reading_rules_name_gives_the_same_function():
    assert tail_scorecard.verdict.verdict is verdict
    assert tail_scorecard.verdict.P_THRESHOLD == P_THRESHOLD
