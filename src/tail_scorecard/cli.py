"""The command line: an application's commands, by default those of us-costs.

For us-costs: check-series, fetch, backtest, score, same-rows, report, and all of them in that order.
For eu-growth (--app eu-growth): find-series; then check-series, fetch, backtest, score, report, and all of
those five in that order.
"""

import argparse
import sys
from pathlib import Path

from tail_scorecard.apps import APPLICATIONS, Application
from tail_scorecard.guard import UsageError, require_reading_rules
from tail_scorecard.sources import SourceError

__all__ = ["UsageError", "main", "require_reading_rules"]

DEFAULT_APP = "us-costs"
ALL = "all"  # every application has it: its steps in order, after the check of its reading rules


def _add_app(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--app", choices=list(APPLICATIONS), default=DEFAULT_APP, help=f"the application (default: {DEFAULT_APP})"
    )


def _all_help(application: Application) -> str:
    *first, last = application.all_steps
    steps = f"{', '.join(first)} and {last}" if first else last
    return f"{steps}, stopping at the first that fails"


def _parser(application: Application = APPLICATIONS[DEFAULT_APP]) -> argparse.ArgumentParser:
    """The parser of one application's commands; the cache and the results default to its directories.

    A command takes --data and --results, and whatever else the application gives it in `options`.
    """
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "--data", type=Path, default=application.data, metavar="DIR", help=f"the cache (default: {application.data})"
    )
    shared.add_argument(
        "--results",
        type=Path,
        default=application.results,
        metavar="DIR",
        help=f"the results (default: {application.results})",
    )
    # No shortened --app: this parser and the one in _application must read the same application.
    parser = argparse.ArgumentParser(prog="tail-scorecard", description=__doc__, allow_abbrev=False)
    _add_app(parser)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in application.commands:
        command = commands.add_parser(name, parents=[shared], help=application.help[name])
        if name in application.options:
            application.options[name](command)
    commands.add_parser(ALL, parents=[shared], help=_all_help(application))
    return parser


def _application(argv: list[str] | None) -> Application:
    """The application named before the command, whose commands the parser then offers."""
    named = argparse.ArgumentParser(prog="tail-scorecard", add_help=False, allow_abbrev=False)
    _add_app(named)
    return APPLICATIONS[named.parse_known_args(argv)[0].app]


def _all(application: Application, args: argparse.Namespace) -> int:
    """The application's steps in order, stopping at the first that fails; none runs without its reading rules."""
    require_reading_rules(application.rules)
    for name in application.all_steps:
        code = application.commands[name](args)
        if code != 0:
            return code
    return 0


def main(argv=None) -> int:
    """Run one command; return 0, or 1 when a series fails its check, or 2 when the command could not run."""
    args = _parser(_application(argv)).parse_args(argv)
    application = APPLICATIONS[args.app]
    try:
        if args.command == ALL:
            return _all(application, args)
        return application.commands[args.command](args)
    except (SourceError, UsageError) as error:
        print(f"tail-scorecard: {error}", file=sys.stderr)
        return 2
