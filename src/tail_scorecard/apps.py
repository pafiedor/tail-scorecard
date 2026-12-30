"""The applications: each has its reading rules, its directories and its commands."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from tail_scorecard.us_costs import commands as us_costs


@dataclass(frozen=True)
class Application:
    """One application of the scorecard, as the command line needs it."""

    name: str
    rules: str  # the reading rules, which must be committed and unmodified before a backtest
    data: Path  # the default cache
    results: Path  # the default results
    commands: dict[str, Callable[[argparse.Namespace], int]]
    help: dict[str, str]  # one line for each command
    all_steps: tuple[str, ...]  # what the command "all" runs, in order


APPLICATIONS: dict[str, Application] = {
    "us-costs": Application(
        name="us-costs",
        rules=us_costs.READING_RULES,
        data=Path("data"),
        results=Path("results"),
        commands=us_costs.COMMANDS,
        help=us_costs.HELP,
        all_steps=us_costs.ALL_STEPS,
    ),
}
