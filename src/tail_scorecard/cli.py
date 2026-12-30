"""The command line: an application's commands, by default those of us-costs.

For us-costs: check-series, fetch, backtest, score, same-rows, report, and all of them in that order.
"""

import argparse
import sys
from pathlib import Path

from tail_scorecard.apps import APPLICATIONS, Application
from tail_scorecard.guard import UsageError, require_reading_rules
from tail_scorecard.sources import SourceError

__all__ = ["UsageError", "main", "require_reading_rules"]

DEFAULT_APP = "us-costs"


def _add_app(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--app", choices=list(APPLICATIONS), default=DEFAULT_APP, help=f"the application (default: {DEFAULT_APP})"
    )


def _parser(application: Application = APPLICATIONS[DEFAULT_APP]) -> argparse.ArgumentParser:
    """The parser of one application's commands; the cache and the results default to its directories."""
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
        if name == "backtest":
            command.add_argument("--targets", nargs="+", metavar="KEY", help="registry keys (default: every target)")
    return parser


def _application(argv: list[str] | None) -> Application:
    """The application named before the command, whose commands the parser then offers."""
    named = argparse.ArgumentParser(prog="tail-scorecard", add_help=False, allow_abbrev=False)
    _add_app(named)
    return APPLICATIONS[named.parse_known_args(argv)[0].app]


def main(argv=None) -> int:
    """Run one command; return 0, or 1 when a series fails its check, or 2 when the command could not run."""
    args = _parser(_application(argv)).parse_args(argv)
    try:
        return APPLICATIONS[args.app].commands[args.command](args)
    except (SourceError, UsageError) as error:
        print(f"tail-scorecard: {error}", file=sys.stderr)
        return 2
