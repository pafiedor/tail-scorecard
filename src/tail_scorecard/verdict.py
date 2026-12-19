"""The reading rules of docs/READING-RULES.md: the words the README may use about a model against a benchmark."""

P_THRESHOLD = 0.10


def verdict(skill_full: float, p_full: float, skill_ex: float) -> str:
    """Return "beats", "beats only in 2021-22" or "does not beat".

    skill_full and p_full are the skill and test p-value over the full sample; skill_ex is the skill with
    2021-22 left out. A missing value (NaN) never satisfies a condition.
    """
    if not (skill_full > 0 and p_full < P_THRESHOLD):
        return "does not beat"
    if skill_ex > 0:
        return "beats"
    return "beats only in 2021-22"
