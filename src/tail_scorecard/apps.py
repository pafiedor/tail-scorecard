"""The applications: each has its reading rules, its directories and its commands."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from tail_scorecard.eu_growth import commands as eu_growth
from tail_scorecard.us_costs import commands as us_costs


@dataclass(frozen=True)
class Application:
    """One application of the scorecard, as the command line needs it."""

    name: str
    rules: str  # the reading rules, which must be committed and unmodified before a backtest and before `all`
    data: Path  # the default cache
    results: Path  # the default results
    commands: dict[str, Callable[[argparse.Namespace], int]]
    help: dict[str, str]  # one line for each command
    all_steps: tuple[str, ...]  # what the command "all" runs, in order; the command line runs it
    # the options a command takes beyond --data and --results: each function adds its command's to the parser
    options: dict[str, Callable[[argparse.ArgumentParser], None]] = field(default_factory=dict)


APPLICATIONS: dict[str, Application] = {
    "us-costs": Application(
        name="us-costs",
        rules=us_costs.READING_RULES,
        data=Path("data"),
        results=Path("results"),
        commands=us_costs.COMMANDS,
        help=us_costs.HELP,
        all_steps=us_costs.ALL_STEPS,
        options=us_costs.OPTIONS,
    ),
    "eu-growth": Application(
        name="eu-growth",
        rules=eu_growth.READING_RULES,
        data=eu_growth.DATA,
        results=eu_growth.RESULTS,
        commands=eu_growth.COMMANDS,
        help=eu_growth.HELP,
        all_steps=eu_growth.ALL_STEPS,
    ),
}
