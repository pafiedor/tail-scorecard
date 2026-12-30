"""The wording rules of docs/READING-RULES-eu-growth.md: the words for a model against a benchmark."""

LABELS = (
    "beats",
    "beats only with 2008-13",
    "beats only with 2020-21",
    "beats only with both episodes",
    "does not beat",
)


def verdict(passes_full: bool, skill_full: float, skill_ex_2020_21: float, skill_ex_2008_13: float) -> str:
    """Return one of `LABELS`.

    `passes_full` is whether the test passes in the full sample (`scoring.passes`) and `skill_full` the skill
    there; the other two are the skill without the windows that touch 2020Q1 to 2021Q4 and without those that
    touch 2008Q1 to 2013Q4. A missing skill (NaN) is not positive.
    """
    if not (passes_full and skill_full > 0):
        return "does not beat"
    without_2020_21, without_2008_13 = skill_ex_2020_21 > 0, skill_ex_2008_13 > 0
    if without_2020_21 and without_2008_13:
        return "beats"
    if without_2020_21:
        return "beats only with 2008-13"
    if without_2008_13:
        return "beats only with 2020-21"
    return "beats only with both episodes"
