"""The series registry and the check of a series' metadata against it."""

import re
from importlib.resources import files

import pandas as pd

COLUMNS = ["key", "family", "role", "description", "source", "code", "title_must_contain", "pub_lag_months"]
EXPECTED_FREQUENCY = "Monthly"  # for a row that does not name its own
LEADING_NOT = re.compile(r"\s*not\b", re.IGNORECASE)  # the word, not a word that begins with its letters


def load_registry(name: str = "registry.csv") -> pd.DataFrame:
    """Read the packaged registry `name`. Empty cells are empty strings, not NaN.

    The fixed columns the file has come first; any further column it has follows, as text.
    """
    with files("tail_scorecard").joinpath(f"data/{name}").open(encoding="utf-8") as f:
        reg = pd.read_csv(f, dtype=str, keep_default_na=False)
    reg["pub_lag_months"] = reg["pub_lag_months"].astype(int)
    fixed = [column for column in COLUMNS if column in reg.columns]
    return reg[[*fixed, *(column for column in reg.columns if column not in COLUMNS)]]


def _cell(row, column: str) -> str:
    """The row's text in `column`; empty when the registry has no such column."""
    return str(row.get(column, "")).strip()


def _wanted(row, column: str) -> list[str]:
    """The parts, split by `;`, that the row's `column` asks for; none when the column is absent or empty."""
    return [part.strip() for part in _cell(row, column).split(";") if part.strip()]


def _lacks(row, column: str, metadata: dict, field: str) -> list[str]:
    """The problem when the metadata `field` lacks any of the parts, split by `;`, that the row's `column` asks for."""
    text = str(metadata.get(field, ""))
    missing = [part for part in _wanted(row, column) if part.lower() not in text.lower()]
    if not missing:
        return []
    name = field.replace("_", " ")
    return [f"{row['key']} ({row['code']}): {name} {text!r} lacks {'; '.join(repr(p) for p in missing)}"]


def _adjustment(row, metadata: dict) -> list[str]:
    """The problem with the seasonal adjustment: a part the row asks for is lacking, or the adjustment is negated.

    "Not Seasonally Adjusted" contains "Seasonally Adjusted". So an adjustment that begins with the word "Not" is
    a problem unless a part the row asks for begins with the word "Not" too; whatever the case of the letters. The
    same test is made of both: "Notional" does not begin with the word.
    """
    wanted = _wanted(row, "seasonal_adjustment_must_contain")
    text = str(metadata.get("seasonal_adjustment", ""))
    if wanted and LEADING_NOT.match(text) and not any(LEADING_NOT.match(part) for part in wanted):
        asked = "; ".join(repr(part) for part in wanted)
        return [
            f"{row['key']} ({row['code']}): seasonal adjustment {text!r} begins with 'Not', "
            f"which {asked} does not ask for"
        ]
    return _lacks(row, "seasonal_adjustment_must_contain", metadata, "seasonal_adjustment")


def check_series(row, metadata: dict, today: pd.Timestamp | None = None) -> list[str]:
    """Return the problems found comparing a series' metadata with its registry row; empty when it matches.

    The title and the frequency are always checked. A row may also name its own `frequency`, parts its units and
    its seasonal adjustment must contain (`units_must_contain`, `seasonal_adjustment_must_contain`), and
    `max_age_months`: the last observation may not be dated more than that many months before `today`, which is
    the current date by default. A column that is absent or empty checks nothing. An adjustment that begins with
    "Not" matches only a row that asks for one that does: "Seasonally Adjusted" is not found in "Not Seasonally
    Adjusted".
    """
    problems = _lacks(row, "title_must_contain", metadata, "title")
    expected = _cell(row, "frequency") or EXPECTED_FREQUENCY
    frequency = str(metadata.get("frequency", ""))
    if not frequency.strip().lower().startswith(expected.lower()):
        problems.append(f"{row['key']} ({row['code']}): frequency {frequency!r}, expected {expected!r}")
    problems += _lacks(row, "units_must_contain", metadata, "units")
    problems += _adjustment(row, metadata)
    max_age = _cell(row, "max_age_months")
    if max_age:
        today = pd.Timestamp.today().normalize() if today is None else today
        end = str(metadata.get("observation_end", ""))
        # an end that cannot be read is NaT, which is not on or after any date
        if not pd.to_datetime(end, errors="coerce") >= today - pd.DateOffset(months=int(max_age)):
            problems.append(
                f"{row['key']} ({row['code']}): last observation {end!r}, more than {max_age} months before "
                f"{today:%Y-%m-%d}"
            )
    return problems
