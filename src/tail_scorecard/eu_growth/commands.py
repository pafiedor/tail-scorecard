"""The commands of eu-growth: find-series, check-series, fetch, backtest, score, report and credit-comovement.

`all` runs check-series to report in that order; the command line runs it, from `ALL_STEPS`. `find-series` comes
before any of them and writes candidates only: the registry is filled by hand from what was confirmed.
`credit-comovement` is a check added after the result and is not a step of `all`.

Every command keeps to this application's own directories. None runs with the cache or the results of the
first application, whose files have other meanings under the same names.
"""

import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from tail_scorecard.eu_growth import report
from tail_scorecard.eu_growth.backtest import HORIZONS, PANELS, ROLES, attach_outcomes, run_backtest
from tail_scorecard.eu_growth.comovement import credit_comovement
from tail_scorecard.eu_growth.scoring import (
    COMPARISON_COLUMNS,
    LABEL_QUANTILE,
    LABELLED,
    SCORECARD_COLUMNS,
    SHARE_COLUMNS,
    by_country,
    scorecard,
    vintage_shares,
)
from tail_scorecard.guard import UsageError, require_key, require_reading_rules
from tail_scorecard.registry import check_series, load_registry
from tail_scorecard.sources import (
    KeyRejected,
    SourceError,
    ecb_series,
    fetch_all,
    fred_metadata,
    fred_search,
    oecd_description,
)

READING_RULES = "docs/READING-RULES-eu-growth.md"
README = "README.md"
DATA = Path("data/eu_growth")
RESULTS = Path("results/eu_growth")
# The directories of the first application (`apps.APPLICATIONS["us-costs"]`), which no command here may use.
FIRST_APPLICATION = "us-costs"
FIRST_APPLICATION_DIRECTORIES = {"cache": Path("data"), "results": Path("results")}

REGISTRY_FILE = "registry_eu_growth.csv"
REGISTRY_COLUMNS = [
    "key",
    "country",
    "role",
    "panel",
    "source",
    "code",
    "title_must_contain",
    "units_must_contain",
    "frequency",
    "seasonal_adjustment_must_contain",
    "max_age_months",
    "pub_lag_months",
]
REGISTRY_PANELS = ("main", "extra")
KEY_PATTERN = re.compile(r"[a-z0-9_]+")  # a key names a cache file: no directory, no dot

# The countries of the application: the member states of the European Union and the United Kingdom, by ISO
# 3166 two-letter code. The names are the words put into a search text, not the names any source uses.
COUNTRIES = {
    "AT": "Austria",
    "BE": "Belgium",
    "BG": "Bulgaria",
    "HR": "Croatia",
    "CY": "Cyprus",
    "CZ": "Czech Republic",
    "DK": "Denmark",
    "EE": "Estonia",
    "FI": "Finland",
    "FR": "France",
    "DE": "Germany",
    "GR": "Greece",
    "HU": "Hungary",
    "IE": "Ireland",
    "IT": "Italy",
    "LV": "Latvia",
    "LT": "Lithuania",
    "LU": "Luxembourg",
    "MT": "Malta",
    "NL": "Netherlands",
    "PL": "Poland",
    "PT": "Portugal",
    "RO": "Romania",
    "SK": "Slovakia",
    "SI": "Slovenia",
    "ES": "Spain",
    "SE": "Sweden",
    "GB": "United Kingdom",
}
EXCLUDED = ("IE", "LU")  # left out of the main panel by the reading rules
# UNVERIFIED search phrases, one per role, for FRED's full-text search. They are not series titles: they were
# written from memory of how such titles read, and only what the search returns is evidence of a series.
SEARCH_TEXTS = {
    "gdp": "Real Gross Domestic Product for {country}",
    "total": "Total Credit to Private Non-Financial Sector, Adjusted for Breaks, for {country}",
    "bank": "Credit to Private Non-Financial Sector by Banks, Adjusted for Breaks, for {country}",
}
SEARCH_LIMIT = 10  # candidates kept for one country and role, best match first
STRESS_KEY = "CLIFS.M.{country}._Z.4F.EC.CLIFS_CI.IDX"  # the form of a country's key in the ECB's CLIFS data

CANDIDATES_FILE = "series_candidates.csv"
SERIES_CHECKED_FILE = "series_checked.csv"
FORECASTS_FILES = {"main": "forecasts.parquet", "all": "forecasts_all.parquet"}
NOTES_FILE = "notes.csv"
SCORECARD_FILE = "scorecard.csv"
TEST_SIZE_FILE = "test_size.csv"
BY_COUNTRY_FILE = "by_country.csv"
ALL_COUNTRIES_FILE = "scorecard_all_countries.csv"
COMOVEMENT_FILE = "credit_comovement.csv"

DESCRIPTION_FIELDS = ["title", "units", "frequency", "seasonal_adjustment", "observation_start", "observation_end"]
CANDIDATE_COLUMNS = ["country", "role", "source", "code", *DESCRIPTION_FIELDS, "last_updated", "result"]
CHECKED_COLUMNS = ["key", "country", "role", "code", *DESCRIPTION_FIELDS, "result"]
CARD_COLUMNS = [*SCORECARD_COLUMNS[:-1], *SHARE_COLUMNS, "label"]
ALL_STEPS = ("check-series", "fetch", "backtest", "score", "report")


def _same_directory(given: Path, other: Path) -> bool:
    """Whether the two paths name one directory, however each is spelled.

    Two that exist are compared as the filesystem sees them, so a spelling in another case on a filesystem that
    ignores case is the same directory. If either does not exist, the resolved paths are compared.
    """
    if given.exists() and other.exists():
        return given.samefile(other)
    return given.resolve() == other.resolve()


def _own_directories(args) -> None:
    """Refuse the cache or the results of the first application as either directory of this one."""
    for given in (args.data, args.results):
        for what, first in FIRST_APPLICATION_DIRECTORIES.items():
            if _same_directory(Path(given), first):
                raise UsageError(
                    f"{given} holds the {what} of {FIRST_APPLICATION}; eu-growth keeps its own "
                    f"(by default {DATA} and {RESULTS})"
                )


def read_registry() -> pd.DataFrame:
    """The registry of this application, refused when a row breaks one of the application's rules.

    A country is one of `COUNTRIES`, by its code; a role one of the four; a panel `main` or `extra`; and Ireland
    and Luxembourg, which the reading rules leave out, are never `main`. A key is a plain name, since it names
    the series' file in the cache, and not the name of a file the backtest writes there. No two rows have one
    key, or one country and role.
    """
    registry = load_registry(REGISTRY_FILE)
    missing = [column for column in REGISTRY_COLUMNS if column not in registry.columns]
    if missing:
        raise UsageError(f"{REGISTRY_FILE} lacks the column {', '.join(missing)}")
    taken = {Path(name).stem for name in FORECASTS_FILES.values()}
    keys, roles = set(), set()
    for row in registry.to_dict("records"):
        where = f"{REGISTRY_FILE}, row {row['key']!r}"
        if not KEY_PATTERN.fullmatch(row["key"]):
            raise UsageError(f"{where}: a key is lower-case letters, digits and underscores")
        if row["key"] in taken:
            raise UsageError(f"{where}: the backtest writes a file of this name in {DATA}")
        if row["key"] in keys:
            raise UsageError(f"{where}: a second row with this key")
        if row["country"] not in COUNTRIES:
            raise UsageError(f"{where}: country {row['country']!r} is not one of the application's country codes")
        if row["role"] not in ROLES:
            raise UsageError(f"{where}: role {row['role']!r} is not one of {', '.join(ROLES)}")
        if row["panel"] not in REGISTRY_PANELS:
            raise UsageError(f"{where}: panel {row['panel']!r} is not one of {', '.join(REGISTRY_PANELS)}")
        if row["country"] in EXCLUDED and row["panel"] == "main":
            raise UsageError(f"{where}: {row['country']} is left out of the main panel by {READING_RULES}")
        if (row["country"], row["role"]) in roles:
            raise UsageError(f"{where}: a second {row['role']} series for {row['country']}")
        keys.add(row["key"])
        roles.add((row["country"], row["role"]))
    return registry


def _series() -> pd.DataFrame:
    """The registry, which must name at least one series."""
    registry = read_registry()
    if registry.empty:
        raise UsageError(
            f"the registry {REGISTRY_FILE} names no series yet; run find-series and fill it in from the "
            "candidates that are confirmed"
        )
    return registry


def _frequency(obs_dates: pd.Series) -> str:
    """The frequency the observation dates show, by the shortest step between two of them."""
    months = np.unique(pd.PeriodIndex(obs_dates, freq="M").asi8)
    if len(months) < 2:
        return ""
    step = int(np.diff(months).min())
    return {1: "Monthly", 3: "Quarterly"}.get(step, f"every {step} months")


def _described(frame: pd.DataFrame) -> dict:
    """What the data of a series with no metadata say of it: its frequency, and its first and last period."""
    periods = frame.loc[frame["value"].notna(), "obs_date"]
    described = dict.fromkeys(DESCRIPTION_FIELDS, "")
    if len(periods):
        described["frequency"] = _frequency(periods)
        described["observation_start"] = f"{periods.min():%Y-%m}"
        described["observation_end"] = f"{periods.max():%Y-%m}"
    return described


def _fred_candidates(country: str, role: str, text: str) -> list[dict]:
    """The rows of one search: a row per series found, or one row saying that none was, or why it failed."""
    blank = {"country": country, "role": role, "source": "fred", "code": ""}
    blank.update(dict.fromkeys([*DESCRIPTION_FIELDS, "last_updated"], ""))
    try:
        found = fred_search(text, limit=SEARCH_LIMIT)
    except KeyRejected:
        raise
    except SourceError as error:
        return [{**blank, "result": str(error)}]
    if found.empty:
        return [{**blank, "result": "none found"}]
    fields = [*DESCRIPTION_FIELDS, "last_updated"]
    return [
        {**blank, "code": str(series["id"]), **{field: str(series[field]) for field in fields}, "result": "candidate"}
        for series in found.to_dict("records")
    ]


def _stress_candidate(country: str) -> dict:
    """Whether the ECB has the country's stress index, and the months it covers."""
    key = STRESS_KEY.format(country=country)
    row = {"country": country, "role": "stress", "source": "ecb", "code": key}
    row.update(dict.fromkeys([*DESCRIPTION_FIELDS, "last_updated"], ""))
    try:
        row.update(_described(ecb_series(key)))
    except SourceError as error:
        return {**row, "result": str(error)}
    return {**row, "result": "exists"}


def _find_series(args) -> int:
    """Search for each country's series and list what is found. The registry is not read and not written.

    For GDP and the two credit ratios, FRED is searched with the role's phrase and the country's name. For the
    stress index, the ECB is asked for the country's key. A search or a key that fails is listed with its
    problem; a rejected FRED key ends the command.
    """
    require_key()
    rows = []
    for country, name in COUNTRIES.items():
        found = [
            row
            for role, text in SEARCH_TEXTS.items()
            for row in _fred_candidates(country, role, text.format(country=name))
        ]
        found.append(_stress_candidate(country))
        for row in found:
            print(" | ".join(row[column] for column in CANDIDATE_COLUMNS))
        rows.extend(found)
    args.results.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=CANDIDATE_COLUMNS).to_csv(args.results / CANDIDATES_FILE, index=False)
    print(f"{len(rows)} rows in {args.results / CANDIDATES_FILE}")
    return 0


def _check_series(args) -> int:
    """List every series of the registry with what is wrong with it; 1 when any series has a problem.

    A FRED series is compared with its registry row by its metadata. An OECD series is downloaded once: every
    dimension must have the value its code asks for, and the row is compared with the labels of the dimensions
    and the last period with a value. An ECB series has no metadata: it is downloaded, and its row is checked
    against what the data show, which is that it exists, its frequency and the age of its last value. A rejected
    FRED key ends the command before anything is written.
    """
    registry = _series()
    if (registry["source"] == "fred").any():
        require_key()
    rows, sound = [], True
    for row in registry.to_dict("records"):
        try:
            if row["source"] == "fred":
                metadata = fred_metadata(row["code"])
            elif row["source"] == "ecb":
                metadata = _described(ecb_series(row["code"]))
            elif row["source"] == "oecd":
                metadata = oecd_description(row["code"])
            else:
                raise SourceError(f"{row['key']}: unknown source {row['source']!r}")
            problems = check_series(row, metadata)
        except KeyRejected:
            raise
        except SourceError as error:
            metadata, problems = {}, [str(error)]
        checked = {column: row[column] for column in ("key", "country", "role", "code")}
        checked.update({field: str(metadata.get(field, "")) for field in DESCRIPTION_FIELDS})
        checked["result"] = "; ".join(problems) if problems else "ok"
        sound = sound and not problems
        rows.append(checked)
        print(" | ".join(checked.values()))
    args.results.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=CHECKED_COLUMNS).to_csv(args.results / SERIES_CHECKED_FILE, index=False)
    return 0 if sound else 1


def _fetch(args) -> int:
    registry = _series()
    if (registry["source"] == "fred").any():
        require_key()
    status = fetch_all(registry, args.data)
    for key, result in status.items():
        print(f"{key}: {result}")
    failed = [result for result in status.values() if result != "ok"]
    if failed:
        raise SourceError(f"{len(failed)} of {len(status)} series were not fetched; the first problem: {failed[0]}")
    return 0


def _cached(args, registry: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The cached series of the registry, by key: those that are there."""
    paths = {key: args.data / f"{key}.parquet" for key in registry["key"]}
    return {key: pd.read_parquet(path) for key, path in paths.items() if path.is_file()}


def _backtest(args) -> int:
    """Run the backtest of the main panel, then of every country, and keep the forecasts in the cache."""
    require_reading_rules(READING_RULES)
    registry = _series()
    cache = _cached(args, registry)
    if not cache:
        raise UsageError(f"{args.data} holds no cached series of the registry; run fetch first")
    for panel in PANELS:
        forecasts, notes = run_backtest(cache, registry, panel)
        attach_outcomes(forecasts, cache, registry).to_parquet(args.data / FORECASTS_FILES[panel], index=False)
        print(f"{FORECASTS_FILES[panel]}: {len(forecasts)} forecasts for {forecasts['country'].nunique()} countries")
    # the notes of the last panel, which is every country: a country dropped from the main panel is among them
    args.results.mkdir(parents=True, exist_ok=True)
    notes.to_csv(args.results / NOTES_FILE, index=False)
    for note in notes.itertuples(index=False):
        print(f"{note.country}: {note.note}")
    return 0


def _forecasts(args, panel: str) -> pd.DataFrame:
    path = args.data / FORECASTS_FILES[panel]
    if not path.is_file():
        raise UsageError(f"{path} is not there; run backtest first")
    return pd.read_parquet(path)


def _absent(forecasts: pd.DataFrame) -> list[str]:
    """What the forecasts lack for the six labelled comparisons, in words; empty when each can be scored."""
    at_quantile = forecasts[np.isclose(forecasts["quantile"], LABEL_QUANTILE)]
    absent = []
    for horizon in HORIZONS:
        models = set(at_quantile.loc[at_quantile["horizon"] == horizon, "model"])
        if not models:
            absent.append(f"no forecast of the {LABEL_QUANTILE:.2f} quantile at {horizon} quarters")
            continue
        wanted = dict.fromkeys(name for pair in LABELLED for name in pair)
        absent.extend(f"no forecast of `{name}` at {horizon} quarters" for name in wanted if name not in models)
    return absent


def scored(forecasts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The scorecard of `forecasts`, with the shares read from vintages beside each row, and the test sizes."""
    card, size = scorecard(forecasts)
    card = card.merge(vintage_shares(forecasts), on=COMPARISON_COLUMNS, how="left", validate="one_to_one")
    return card[CARD_COLUMNS], size


def _score(args) -> int:
    """Write the scorecard, the test sizes, skill by country, and the unlabelled scorecard of every country.

    The scorecard must end with the six labels of the reading rules. If a horizon never started, or a labelled
    comparison lacks one of its two models, nothing is written: fewer labels would read as a result.
    """
    forecasts, everyone = _forecasts(args, "main"), _forecasts(args, "all")
    absent = _absent(forecasts)
    labelled = len(HORIZONS) * len(LABELLED)
    if not absent:
        card, size = scored(forecasts)
        if card["label"].notna().sum() != labelled or len(size) != labelled:
            absent = [f"{int(card['label'].notna().sum())} comparisons could be labelled"]
    if absent:
        raise UsageError(
            f"{args.data / FORECASTS_FILES['main']}: {'; '.join(absent)}. The six labelled comparisons cannot all "
            "be scored, so nothing was written"
        )
    numbers, _ = scored(everyone)
    numbers["label"] = np.nan  # the rules label the main panel only: with every country, numbers and no words
    args.results.mkdir(parents=True, exist_ok=True)
    card.to_csv(args.results / SCORECARD_FILE, index=False)
    size.to_csv(args.results / TEST_SIZE_FILE, index=False)
    by_country(forecasts).to_csv(args.results / BY_COUNTRY_FILE, index=False)
    numbers.to_csv(args.results / ALL_COUNTRIES_FILE, index=False)
    print(f"{len(card)} scorecard rows, {labelled} labelled, in {args.results / SCORECARD_FILE}")
    return 0


def _report(args) -> int:
    """Write the three charts and, between its markers, this application's result in the README."""
    forecasts = _forecasts(args, "main")
    for name in (SCORECARD_FILE, TEST_SIZE_FILE):
        if not (args.results / name).is_file():
            raise UsageError(f"{args.results / name} is not there; run score first")
    card, size = pd.read_csv(args.results / SCORECARD_FILE), pd.read_csv(args.results / TEST_SIZE_FILE)
    try:
        block = report.result_markdown(card, size)
    except ValueError as error:
        raise UsageError(f"{args.results / SCORECARD_FILE}: {error}; run score again") from None
    registry = read_registry()
    credit = report.credit_measures(_cached(args, registry), registry)
    for path in report.write_charts(card, forecasts, credit, args.results):
        print(path)
    readme = Path(README)
    text = readme.read_text(encoding="utf-8") if readme.is_file() else ""
    if report.START_MARKER in text and report.END_MARKER in text:
        report.update_readme(readme, block, report.START_MARKER, report.END_MARKER)
        print(f"{README}: result updated")
    else:
        print(f"{README}: no result markers here, left as it is")
    return 0


def _credit_comovement(args) -> int:
    """Write how closely the two credit measures of each country of the main panel move together: numbers only.

    A check made after the result. It reads the cached credit series and writes one file; it reads no forecast
    and changes no score, and it is not a step of `all`.
    """
    registry = _series()
    cache = _cached(args, registry)
    if not cache:
        raise UsageError(f"{args.data} holds no cached series of the registry; run fetch first")
    table = credit_comovement(report.credit_measures(cache, registry))
    args.results.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.results / COMOVEMENT_FILE, index=False)
    medians = table.groupby("period", sort=False)[["correlation", "mean_abs_gap"]].median()
    for period, row in medians.iterrows():
        print(f"{period}: median correlation {row['correlation']:.2f}, median gap {row['mean_abs_gap']:.1f} points")
    print(f"{table['country'].nunique()} countries in {args.results / COMOVEMENT_FILE}")
    return 0


def _in_own_directories(command: Callable) -> Callable:
    def run(args) -> int:
        _own_directories(args)
        return command(args)

    return run


COMMANDS = {
    name: _in_own_directories(command)
    for name, command in {
        "find-series": _find_series,
        "check-series": _check_series,
        "fetch": _fetch,
        "backtest": _backtest,
        "score": _score,
        "report": _report,
        "credit-comovement": _credit_comovement,
    }.items()
}
HELP = {
    "find-series": "search FRED and the ECB for each country's series and list the candidates",
    "check-series": "compare each series of the registry with what its source says of it",
    "fetch": "fetch every series into the data directory, with its vintages where the source keeps them",
    "backtest": "run the walk-forward backtest of the country panel on the cached series",
    "score": "score the forecasts into the scorecard, with the measured size of the test",
    "report": "write the charts and the README's result for this application",
    "credit-comovement": "write how closely the two credit measures move together, by country (after the result)",
}
