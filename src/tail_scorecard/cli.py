"""The command line: check-series, fetch, backtest, score, report, and all of them in that order."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from tail_scorecard import report
from tail_scorecard.backtest import PREDICTORS, attach_outcomes, run_backtest
from tail_scorecard.registry import check_series, load_registry
from tail_scorecard.scoring import scorecard
from tail_scorecard.sources import KEY_VARIABLE, KeyRejected, SourceError, fetch_all, fred_metadata, load_cache

READING_RULES = "docs/READING-RULES.md"
README = "README.md"
FORECASTS_FILE = "forecasts.parquet"
NOTES_FILE = "notes.csv"
SCORECARD_FILE = "scorecard.csv"
SERIES_CHECKED_FILE = "series_checked.csv"
METADATA_FIELDS = ["title", "frequency", "seasonal_adjustment", "observation_start"]
ALL_STEPS = ("check-series", "fetch", "backtest", "score", "report")


class UsageError(Exception):
    """The command cannot run as asked. The message is one line."""


def _git(*args: str, cwd: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)


def _require_reading_rules() -> None:
    """Refuse unless the reading rules are in HEAD, and unchanged, in the repository of the working directory."""
    refusal = f"{READING_RULES} must be committed and unmodified before a backtest"
    try:
        top = _git("rev-parse", "--show-toplevel")
        if top.returncode != 0:
            raise UsageError(f"{refusal}: the working directory is not in a git repository")
        root = top.stdout.strip()
        if _git("cat-file", "-e", f"HEAD:{READING_RULES}", cwd=root).returncode != 0:
            raise UsageError(f"{refusal}: it is not committed")
        if _git("diff", "--quiet", "HEAD", "--", READING_RULES, cwd=root).returncode != 0:
            raise UsageError(f"{refusal}: it differs from the committed file")
    except OSError:
        raise UsageError(f"{refusal}: git could not be run") from None


def _require_key() -> None:
    if not os.environ.get(KEY_VARIABLE, "").strip():
        raise SourceError(f"{KEY_VARIABLE} is not set; set it to a FRED API key in the environment")


def _check_series(args) -> int:
    """List every FRED series with its metadata and what is wrong with it; 1 when any series has a problem.

    A problem with one series is listed in its row. A rejected key is not one: it ends the command at once,
    before the results file is written, and reaches `main` as an error.
    """
    _require_key()
    rows = []
    for row in load_registry().to_dict("records"):
        if row["source"] != "fred":
            continue
        try:
            metadata = fred_metadata(row["code"])
            problems = check_series(row, metadata)
        except KeyRejected:
            raise
        except SourceError as error:
            metadata, problems = {}, [str(error)]
        checked = {"key": row["key"], "code": row["code"]}
        checked.update({field: str(metadata.get(field, "")) for field in METADATA_FIELDS})
        checked["result"] = "; ".join(problems) if problems else "ok"
        rows.append(checked)
        print(" | ".join(checked.values()))
    args.results.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["key", "code", *METADATA_FIELDS, "result"]).to_csv(
        args.results / SERIES_CHECKED_FILE, index=False
    )
    return 0 if all(row["result"] == "ok" for row in rows) else 1


def _fetch(args) -> int:
    _require_key()
    status = fetch_all(load_registry(), args.data)
    for key, result in status.items():
        print(f"{key}: {result}")
    failed = [result for result in status.values() if result != "ok"]
    if failed:
        raise SourceError(f"{len(failed)} of {len(status)} series were not fetched; the first problem: {failed[0]}")
    return 0


def _backtest(args) -> int:
    _require_reading_rules()
    registry = load_registry()
    targets = getattr(args, "targets", None)
    known = set(registry.loc[registry["role"] == "target", "key"])
    unknown = [target for target in targets or [] if target not in known]
    if unknown:
        raise UsageError(f"not a target in the registry: {', '.join(unknown)}")
    cache = load_cache(args.data) if args.data.is_dir() else {}
    missing = [key for key in PREDICTORS if key not in cache]
    if missing:
        raise UsageError(f"{args.data} holds no cached series for {', '.join(missing)}; run fetch first")
    forecasts, notes = run_backtest(cache, registry, targets)
    attach_outcomes(forecasts, cache).to_parquet(args.data / FORECASTS_FILE, index=False)
    args.results.mkdir(parents=True, exist_ok=True)
    notes.to_csv(args.results / NOTES_FILE, index=False)
    for note in notes.itertuples(index=False):
        print(f"{note.target}: {note.note}")
    print(f"{len(forecasts)} forecasts for {forecasts['target'].nunique()} targets")
    return 0


def _forecasts(args) -> pd.DataFrame:
    path = args.data / FORECASTS_FILE
    if not path.is_file():
        raise UsageError(f"{path} is not there; run backtest first")
    return pd.read_parquet(path)


def _score(args) -> int:
    card = scorecard(_forecasts(args))
    args.results.mkdir(parents=True, exist_ok=True)
    card.to_csv(args.results / SCORECARD_FILE, index=False)
    print(f"{len(card)} scorecard rows in {args.results / SCORECARD_FILE}")
    return 0


def _report(args) -> int:
    forecasts = _forecasts(args)
    for name, step in ((SCORECARD_FILE, "score"), (NOTES_FILE, "backtest")):
        if not (args.results / name).is_file():
            raise UsageError(f"{args.results / name} is not there; run {step} first")
    card = pd.read_csv(args.results / SCORECARD_FILE)
    notes = pd.read_csv(args.results / NOTES_FILE)
    for path in report.write_charts(card, forecasts, args.results):
        print(path)
    readme = Path(README)
    text = readme.read_text(encoding="utf-8") if readme.is_file() else ""
    if report.START_MARKER in text and report.END_MARKER in text:
        report.update_readme(readme, report.result_markdown(card, notes))
        print(f"{README}: result updated")
    else:
        print(f"{README}: no result markers here, left as it is")
    return 0


def _all(args) -> int:
    _require_reading_rules()
    for name in ALL_STEPS:
        code = COMMANDS[name](args)
        if code != 0:
            return code
    return 0


COMMANDS = {
    "check-series": _check_series,
    "fetch": _fetch,
    "backtest": _backtest,
    "score": _score,
    "report": _report,
    "all": _all,
}
HELP = {
    "check-series": "compare each FRED series' metadata with the registry",
    "fetch": "fetch every vintage of every series into the data directory",
    "backtest": "run the real-time backtest on the cached series",
    "score": "score the forecasts into the scorecard",
    "report": "write the charts and the README's result",
    "all": "check-series, fetch, backtest, score and report, stopping at the first that fails",
}


def _parser() -> argparse.ArgumentParser:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--data", type=Path, default=Path("data"), metavar="DIR", help="the cache (default: data)")
    shared.add_argument(
        "--results", type=Path, default=Path("results"), metavar="DIR", help="the results (default: results)"
    )
    parser = argparse.ArgumentParser(prog="tail-scorecard", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in COMMANDS:
        command = commands.add_parser(name, parents=[shared], help=HELP[name])
        if name == "backtest":
            command.add_argument("--targets", nargs="+", metavar="KEY", help="registry keys (default: every target)")
    return parser


def main(argv=None) -> int:
    """Run one command; return 0, or 1 when a series fails its check, or 2 when the command could not run."""
    args = _parser().parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except (SourceError, UsageError) as error:
        print(f"tail-scorecard: {error}", file=sys.stderr)
        return 2
