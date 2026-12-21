"""The command line: check-series, fetch, backtest, score, report, same-rows, and all of them in that order."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from tail_scorecard import report
from tail_scorecard.backtest import PREDICTORS, attach_outcomes, run_backtest
from tail_scorecard.registry import check_series, load_registry
from tail_scorecard.same_rows import same_rows_check, same_rows_forecasts
from tail_scorecard.scoring import scorecard
from tail_scorecard.sources import (
    GSCPI_URL,
    KEY_VARIABLE,
    KeyRejected,
    SourceError,
    fetch_all,
    fred_metadata,
    gscpi_latest,
    load_cache,
)

READING_RULES = "docs/READING-RULES.md"
README = "README.md"
FORECASTS_FILE = "forecasts.parquet"
NOTES_FILE = "notes.csv"
SCORECARD_FILE = "scorecard.csv"
SERIES_CHECKED_FILE = "series_checked.csv"
SAME_ROWS_FILE = "same_rows_check.csv"
INDEX_KEY = "gscpi"
INDEX_SOURCE = "nyfed_gscpi"
METADATA_FIELDS = ["title", "frequency", "seasonal_adjustment", "observation_start"]
SOURCE_FIELDS = ["source_url", "fetch_date", "observation_end"]  # filled for the series that has no metadata
CHECKED_COLUMNS = ["key", "code", *METADATA_FIELDS, "result", *SOURCE_FIELDS]
NO_METADATA = "no metadata to check"
ALL_STEPS = ("check-series", "fetch", "backtest", "score", "report", "same-rows")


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


def _index_row(row: dict, data_dir: Path) -> tuple[dict, bool]:
    """The supply-chain index's row of the series list, and whether it could be filled.

    The source gives no metadata to check, so the row says where the data comes from, the day it was fetched
    and the months it covers. These are read from the cached file when there is one, since that is the data a
    backtest uses and its vintage date is the day it was fetched; otherwise the index is downloaded now.
    """
    checked = {"key": row["key"], "code": row["code"], **dict.fromkeys(METADATA_FIELDS, ""), "result": NO_METADATA}
    checked.update(dict.fromkeys(SOURCE_FIELDS, ""))
    checked["source_url"] = GSCPI_URL
    cached = data_dir / f"{row['key']}.parquet"
    try:
        frame = pd.read_parquet(cached) if cached.is_file() else gscpi_latest()
    except SourceError as error:
        checked["result"] = str(error)
        return checked, False
    months = frame.loc[frame["value"].notna(), "obs_date"]
    checked["fetch_date"] = f"{frame['realtime_start'].max():%Y-%m-%d}"
    checked["observation_start"] = f"{months.min():%Y-%m-%d}"
    checked["observation_end"] = f"{months.max():%Y-%m-%d}"
    return checked, True


def _check_series(args) -> int:
    """List every series with what is wrong with it; 1 when any series has a problem.

    A FRED series is listed with its metadata, compared with the registry. The supply-chain index has no
    metadata: it is listed with its source address, the day it was fetched and the months it covers, and its
    problem can only be that it could not be fetched. A problem with one series is listed in its row. A
    rejected key is not one: it ends the command at once, before the results file is written, and reaches
    `main` as an error.
    """
    _require_key()
    rows, sound = [], True
    for row in load_registry().to_dict("records"):
        if row["source"] == INDEX_SOURCE:
            checked, filled = _index_row(row, args.data)
            sound = sound and filled
        elif row["source"] == "fred":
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
            sound = sound and not problems
        else:
            continue
        rows.append(checked)
        print(" | ".join(checked.values()))
    args.results.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=CHECKED_COLUMNS).to_csv(args.results / SERIES_CHECKED_FILE, index=False)
    return 0 if sound else 1


def _fetch(args) -> int:
    _require_key()
    status = fetch_all(load_registry(), args.data)
    for key, result in status.items():
        print(f"{key}: {result}")
    failed = [result for result in status.values() if result != "ok"]
    if failed:
        raise SourceError(f"{len(failed)} of {len(status)} series were not fetched; the first problem: {failed[0]}")
    return 0


def _cache(args) -> dict[str, pd.DataFrame]:
    """The cached series, which must include every predictor."""
    cache = load_cache(args.data) if args.data.is_dir() else {}
    missing = [key for key in PREDICTORS if key not in cache]
    if missing:
        raise UsageError(f"{args.data} holds no cached series for {', '.join(missing)}; run fetch first")
    return cache


def _backtest(args) -> int:
    _require_reading_rules()
    registry = load_registry()
    targets = getattr(args, "targets", None)
    known = set(registry.loc[registry["role"] == "target", "key"])
    unknown = [target for target in targets or [] if target not in known]
    if unknown:
        raise UsageError(f"not a target in the registry: {', '.join(unknown)}")
    cache = _cache(args)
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
        checked = (args.results / SAME_ROWS_FILE).is_file()
        report.update_readme(readme, report.result_markdown(card, notes, same_rows_checked=checked))
        print(f"{README}: result updated")
    else:
        print(f"{README}: no result markers here, left as it is")
    return 0


def _same_rows(args) -> int:
    """Write the same-rows check: numbers only, beside the scorecard, which it reads and leaves as it is."""
    _require_reading_rules()
    cache = _cache(args)
    forecasts = attach_outcomes(same_rows_forecasts(cache, load_registry()), cache)
    published = args.results / SCORECARD_FILE
    check = same_rows_check(forecasts, pd.read_csv(published) if published.is_file() else None)
    args.results.mkdir(parents=True, exist_ok=True)
    check.to_csv(args.results / SAME_ROWS_FILE, index=False)
    print(f"{len(check)} rows in {args.results / SAME_ROWS_FILE}")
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
    "same-rows": _same_rows,
    "all": _all,
}
HELP = {
    "check-series": "compare each FRED series' metadata with the registry, and list the supply-chain index",
    "fetch": "fetch every vintage of every series into the data directory",
    "backtest": "run the real-time backtest on the cached series",
    "score": "score the forecasts into the scorecard",
    "report": "write the charts and the README's result",
    "same-rows": "score the supply-chain model against benchmarks fitted on the rows it is fitted on",
    "all": "check-series, fetch, backtest, score, report and same-rows, stopping at the first that fails",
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
