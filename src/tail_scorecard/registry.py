"""The series registry and the check of a series' metadata against it."""

from importlib.resources import files

import pandas as pd

COLUMNS = ["key", "family", "role", "description", "source", "code", "title_must_contain", "pub_lag_months"]
EXPECTED_FREQUENCY = "Monthly"


def load_registry() -> pd.DataFrame:
    """Read the packaged registry. Empty cells are empty strings, not NaN."""
    with files("tail_scorecard").joinpath("data/registry.csv").open(encoding="utf-8") as f:
        reg = pd.read_csv(f, dtype=str, keep_default_na=False)
    reg["pub_lag_months"] = reg["pub_lag_months"].astype(int)
    return reg[COLUMNS]


def check_series(row, metadata: dict) -> list[str]:
    """Return the problems found comparing a series' metadata with its registry row; empty when it matches."""
    problems = []
    title = str(metadata.get("title", ""))
    wanted = [part.strip() for part in str(row["title_must_contain"]).split(";") if part.strip()]
    missing = [part for part in wanted if part.lower() not in title.lower()]
    if missing:
        problems.append(f"{row['key']} ({row['code']}): title {title!r} lacks {'; '.join(repr(p) for p in missing)}")
    frequency = str(metadata.get("frequency", ""))
    if not frequency.strip().lower().startswith(EXPECTED_FREQUENCY.lower()):
        problems.append(f"{row['key']} ({row['code']}): frequency {frequency!r}, expected {EXPECTED_FREQUENCY!r}")
    return problems
