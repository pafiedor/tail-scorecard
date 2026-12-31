"""Fetch every vintage of the registry's series and keep them in a local cache.

The FRED key is read from the environment and sent only as a request parameter. No message raised or returned
from this module contains it.
"""

import datetime as dt
import io
import os
import re
import time
from pathlib import Path

import pandas as pd
import requests
from python_calamine import CalamineError, CalamineWorkbook

from tail_scorecard import __version__

FRED_SERIES_URL = "https://api.stlouisfed.org/fred/series"
FRED_OBSERVATIONS_URL = "https://api.stlouisfed.org/fred/series/observations"
FRED_SEARCH_URL = "https://api.stlouisfed.org/fred/series/search"
GSCPI_URL = "https://www.newyorkfed.org/medialibrary/research/interactives/gscpi/downloads/gscpi_data.xlsx"
ECB_DATA_URL = "https://data-api.ecb.europa.eu/service/data"
OECD_DATA_URL = "https://sdmx.oecd.org/public/rest/data"

KEY_VARIABLE = "FRED_API_KEY"
USER_AGENT_VARIABLE = "TAIL_SCORECARD_USER_AGENT"
USER_AGENT = f"tail-scorecard/{__version__} (+https://github.com/pafiedor/tail-scorecard)"
TIMEOUT_SECONDS = 60

FIRST_REALTIME = "1776-07-04"
LAST_REALTIME = "9999-12-31"
OPEN_END = pd.Timestamp("2262-01-01")  # stands for FRED's 9999-12-31, which a pandas timestamp cannot hold
PAGE_LIMIT = 100000

MAX_ATTEMPTS = 5
BACKOFF_SECONDS = 2.0  # doubled after each failed attempt

COLUMNS = ["obs_date", "value", "realtime_start", "realtime_end"]
SEARCH_COLUMNS = [
    "id",
    "title",
    "units",
    "frequency",
    "seasonal_adjustment",
    "observation_start",
    "observation_end",
    "last_updated",
]
DATE_TEXT_FORMATS = ("%Y-%m-%d", "%d-%b-%Y", "%b-%Y", "%Y-%m")
PERIOD = re.compile(r"\d{4}-(\d{2}|Q[1-4])")  # a month or a quarter, as the ECB and the OECD write it
OECD_CODE = re.compile(r"([\w.]+,[\w@.]+)/([^/]+)", re.ASCII)  # <agency>,<dataflow>/<key>
OECD_KEY_PART = re.compile(r"\w+", re.ASCII)  # one value: not empty, no `+` between several, no `*`
OECD_DIMENSIONS = [  # the parts of a key, in order
    "FREQ",
    "ADJUSTMENT",
    "REF_AREA",
    "SECTOR",
    "COUNTERPART_SECTOR",
    "TRANSACTION",
    "INSTR_ASSET",
    "ACTIVITY",
    "EXPENDITURE",
    "UNIT_MEASURE",
    "PRICE_BASE",
    "TRANSFORMATION",
    "TABLE_IDENTIFIER",
]


class SourceError(Exception):
    """A source could not be read. The message is one line and never contains the API key."""


class KeyRejected(SourceError):
    """FRED refused the API key itself, so no request with it can succeed."""


def _default_get(url, params):
    headers = {"User-Agent": os.environ.get(USER_AGENT_VARIABLE) or USER_AGENT}
    return requests.get(url, params=params, headers=headers, timeout=TIMEOUT_SECONDS)


def _api_key() -> str:
    key = os.environ.get(KEY_VARIABLE, "").strip()
    if not key:
        raise SourceError(f"{KEY_VARIABLE} is not set; set it to a FRED API key in the environment")
    return key


def _scrub(text: str, secret) -> str:
    """One line of text with the key, and anything passed as an api_key parameter, removed."""
    if secret:
        text = text.replace(str(secret), "***")
    text = re.sub(r"api_key=[^&\s'\")]*", "api_key=***", text)
    return " ".join(text.split())


def _error_message(response) -> str:
    try:
        return str(response.json().get("error_message", ""))
    except (ValueError, AttributeError):
        return ""


def _request(url, params, get, sleep, what):
    """GET with retries. A rate limit, a server error or a failed connection is retried with back-off."""
    get = _default_get if get is None else get
    sleep = time.sleep if sleep is None else sleep
    secret = (params or {}).get("api_key")
    problem = ""
    for attempt in range(MAX_ATTEMPTS):
        try:
            response = get(url, params)
        except requests.RequestException as error:
            problem = f"{type(error).__name__}: {error}"
        else:
            status = response.status_code
            if status == 200:
                return response
            detail = _error_message(response)
            problem = f"HTTP {status}: {detail}" if detail else f"HTTP {status}"
            if status != 429 and status < 500:
                if "api_key" in detail:
                    raise KeyRejected(
                        _scrub(f"{what}: the key in {KEY_VARIABLE} was rejected ({problem})", secret)
                    ) from None
                raise SourceError(_scrub(f"{what}: {problem}", secret))
        if attempt < MAX_ATTEMPTS - 1:
            sleep(BACKOFF_SECONDS * 2**attempt)
    raise SourceError(
        _scrub(f"{what}: gave up after {MAX_ATTEMPTS} attempts; last problem: {problem}", secret)
    ) from None


def _fred_json(url, params, get, sleep, what) -> dict:
    response = _request(url, params, get, sleep, what)
    try:
        payload = response.json()
    except ValueError:
        raise SourceError(f"{what}: the response was not JSON") from None
    if not isinstance(payload, dict):
        raise SourceError(f"{what}: the response was not a JSON object")
    return payload


def fred_metadata(code: str, get=None, sleep=None) -> dict:
    """The FRED metadata of one series: title, frequency, units, observation_end and so on."""
    what = f"FRED metadata for {code}"
    params = {"series_id": code, "api_key": _api_key(), "file_type": "json"}
    payload = _fred_json(FRED_SERIES_URL, params, get, sleep, what)
    try:
        return dict(payload["seriess"][0])
    except (KeyError, IndexError, TypeError, ValueError):
        raise SourceError(f"{what}: the response holds no series") from None


def fred_search(text: str, limit: int = 20, get=None, sleep=None) -> pd.DataFrame:
    """The series FRED's full-text search finds for `text`, best match first, at most `limit` of them."""
    what = f"FRED search for {text!r}"
    params = {"search_text": text, "api_key": _api_key(), "file_type": "json", "limit": limit}
    payload = _fred_json(FRED_SEARCH_URL, params, get, sleep, what)
    try:
        rows = [{column: entry[column] for column in SEARCH_COLUMNS} for entry in payload["seriess"]]
    except (KeyError, TypeError):
        raise SourceError(f"{what}: the response holds no list of series") from None
    return pd.DataFrame(rows, columns=SEARCH_COLUMNS)


def _realtime_end(text: str) -> pd.Timestamp:
    return OPEN_END if text == LAST_REALTIME else pd.Timestamp(text)


def fred_vintages(code: str, get=None, sleep=None) -> pd.DataFrame:
    """Every value FRED has ever published for one series, each with the dates between which it was current."""
    what = f"FRED observations for {code}"
    params = {
        "series_id": code,
        "api_key": _api_key(),
        "file_type": "json",
        "realtime_start": FIRST_REALTIME,
        "realtime_end": LAST_REALTIME,
        "limit": PAGE_LIMIT,
        "offset": 0,
    }
    observations = []
    while True:
        payload = _fred_json(FRED_OBSERVATIONS_URL, params, get, sleep, what)
        try:
            count = int(payload["count"])
            observations.extend(payload["observations"])
        except (KeyError, TypeError, ValueError):
            raise SourceError(f"{what}: the response holds no observations") from None
        params = {**params, "offset": params["offset"] + PAGE_LIMIT}
        if params["offset"] >= count:
            break
    try:
        frame = pd.DataFrame(
            {
                "obs_date": [pd.Timestamp(o["date"]).to_period("M").to_timestamp() for o in observations],
                "value": [float("nan") if o["value"] == "." else float(o["value"]) for o in observations],
                "realtime_start": [pd.Timestamp(o["realtime_start"]) for o in observations],
                "realtime_end": [_realtime_end(o["realtime_end"]) for o in observations],
            }
        )
    except (KeyError, TypeError, ValueError):
        raise SourceError(f"{what}: an observation could not be read") from None
    return _typed(frame)


def _typed(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame[COLUMNS].reset_index(drop=True)
    frame["value"] = frame["value"].astype(float)
    for column in ("obs_date", "realtime_start", "realtime_end"):
        frame[column] = frame[column].astype("datetime64[ns]")
    return frame


def _as_date(cell):
    if isinstance(cell, dt.date):
        return pd.Timestamp(cell)
    if isinstance(cell, str):
        for date_format in DATE_TEXT_FORMATS:
            try:
                return pd.Timestamp(dt.datetime.strptime(cell.strip(), date_format))
            except ValueError:
                continue
    return None


def _as_number(cell):
    if isinstance(cell, (int, float)) and not isinstance(cell, bool):
        return float(cell)
    return None


def _gscpi_frame(sheets, fetch_date: pd.Timestamp) -> pd.DataFrame:
    """Find the date column and the index column by what the cells hold.

    `sheets` is a list of (name, rows). The pair chosen is the date column and number column, in any sheet, with
    the most rows holding both; on a tie the first sheet and the leftmost columns win.
    """
    best = []
    for _name, rows in sheets:
        width = max((len(row) for row in rows), default=0)
        dates = [{i: _as_date(row[j]) for i, row in enumerate(rows) if j < len(row)} for j in range(width)]
        numbers = [{i: _as_number(row[j]) for i, row in enumerate(rows) if j < len(row)} for j in range(width)]
        for j in range(width):
            if not any(d is not None for d in dates[j].values()):
                continue
            for k in range(width):
                pairs = [
                    (d, numbers[k][i]) for i, d in dates[j].items() if d is not None and numbers[k].get(i) is not None
                ]
                if k != j and len(pairs) > len(best):
                    best = pairs
    if not best:
        raise SourceError("supply-chain index: no column of dates beside a column of numbers was found in the file")
    frame = pd.DataFrame(
        {
            "obs_date": [d.to_period("M").to_timestamp() for d, _ in best],
            "value": [v for _, v in best],
            "realtime_start": fetch_date,
            "realtime_end": OPEN_END,
        }
    )
    return _typed(frame)


def gscpi_latest(get=None, sleep=None) -> pd.DataFrame:
    """The supply-chain index as published today: one vintage, dated the day it was fetched."""
    what = "supply-chain index"
    fetch_date = pd.Timestamp.today().normalize()
    response = _request(GSCPI_URL, {}, get, sleep, what)
    try:
        workbook = CalamineWorkbook.from_filelike(io.BytesIO(response.content))
        sheets = [(name, workbook.get_sheet_by_name(name).to_python()) for name in workbook.sheet_names]
    except (CalamineError, OSError, TypeError, ValueError) as error:
        raise SourceError(_scrub(f"{what}: the file could not be read as a workbook ({error})", None)) from None
    return _gscpi_frame(sheets, fetch_date)


def _period_date(text: str) -> pd.Timestamp:
    """The first day of a month (`2020-01`) or of a quarter (`2020-Q1`)."""
    if not PERIOD.fullmatch(text):
        raise ValueError(f"{text!r} is not a month or a quarter")
    return pd.Period(text).to_timestamp()


def _csv_table(response, what: str) -> pd.DataFrame:
    """The CSV a statistical data service answers with, every cell as text."""
    try:
        return pd.read_csv(io.BytesIO(response.content), dtype=str, keep_default_na=False)
    except ValueError as error:
        raise SourceError(_scrub(f"{what}: the response could not be read as a series ({error})", None)) from None


def _one_vintage(table: pd.DataFrame, fetch_date: pd.Timestamp, what: str) -> pd.DataFrame:
    """The one series in `table`, by its `TIME_PERIOD` and `OBS_VALUE`, as one vintage dated `fetch_date`."""
    try:
        frame = pd.DataFrame(
            {
                "obs_date": [_period_date(text) for text in table["TIME_PERIOD"]],
                "value": [float(text) if text else float("nan") for text in table["OBS_VALUE"]],
                "realtime_start": fetch_date,
                "realtime_end": OPEN_END,
            }
        )
    except (KeyError, ValueError) as error:
        raise SourceError(_scrub(f"{what}: the response could not be read as a series ({error})", None)) from None
    if frame.empty:
        raise SourceError(f"{what}: the response holds no observations")
    if frame["obs_date"].duplicated().any():
        raise SourceError(f"{what}: the response holds more than one value for a period")
    return _typed(frame)


def ecb_series(key: str, get=None, sleep=None) -> pd.DataFrame:
    """One monthly or quarterly ECB series as published today: one vintage, dated the day it was fetched.

    `key` is the full series key, `<dataflow>.<rest>`.
    """
    what = f"ECB series {key}"
    dataflow, _, rest = key.partition(".")
    if not dataflow or not rest:
        raise SourceError(f"{what}: the key is not of the form <dataflow>.<rest>")
    fetch_date = pd.Timestamp.today().normalize()
    response = _request(f"{ECB_DATA_URL}/{dataflow}/{rest}", {"format": "csvdata"}, get, sleep, what)
    return _one_vintage(_csv_table(response, what), fetch_date, what)


def _oecd_download(code: str, get, sleep) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The table the OECD returns for one series, every cell as text, and the series as a one-vintage frame.

    One request. Every row must have, in each dimension, the value the key asks for.
    """
    what = f"OECD series {' '.join(code.split())}"
    form = OECD_CODE.fullmatch(code)
    if not form:
        raise SourceError(f"{what}: the code is not of the form <agency>,<dataflow>/<key>")
    flow, key = form.groups()
    parts = key.split(".")
    if len(parts) != len(OECD_DIMENSIONS) or not all(OECD_KEY_PART.fullmatch(part) for part in parts):
        raise SourceError(f"{what}: the key does not give one value for each of the {len(OECD_DIMENSIONS)} dimensions")
    fetch_date = pd.Timestamp.today().normalize()
    # the comma after the dataflow is followed by its version: none, which is the latest
    response = _request(f"{OECD_DATA_URL}/{flow},/{key}", {"format": "csvfilewithlabels"}, get, sleep, what)
    table = _csv_table(response, what)
    for dimension, asked in zip(OECD_DIMENSIONS, parts, strict=True):
        if dimension not in table.columns:
            raise SourceError(f"{what}: the response could not be read as a series (no column {dimension})")
        other = table.loc[table[dimension] != asked, dimension]
        if not other.empty:
            raise SourceError(_scrub(f"{what}: {dimension} is {other.iloc[0]!r}, not {asked!r}", None))
    # the OECD's rows are in no order
    return table, _one_vintage(table, fetch_date, what).sort_values("obs_date", ignore_index=True)


def oecd_series(code: str, get=None, sleep=None) -> pd.DataFrame:
    """One monthly or quarterly OECD series as published today: one vintage, dated the day it was fetched.

    `code` is `<agency>,<dataflow>/<key>`, the key with one value for each dimension.
    """
    return _oecd_download(code, get, sleep)[1]


def oecd_description(code: str, get=None, sleep=None) -> dict:
    """What the OECD says of one series, by the labels of its dimensions, and its first and last period.

    It takes one download of the series, which must be one that `oecd_series` accepts. The periods are those with
    a value, as `YYYY-MM` of their first month; both are empty when no period has one.
    """
    table, frame = _oecd_download(code, get, sleep)
    try:
        labels = table.iloc[0]
        described = {
            "title": f"{labels['Transaction']}, {labels['Reference area']}",
            "units": f"{labels['Unit of measure']}, {labels['Price base']}",
            "frequency": labels["Frequency of observation"],
            "seasonal_adjustment": labels["Adjustment"],
        }
    except KeyError as error:
        raise SourceError(f"OECD series {code}: the response has no column {error}") from None
    periods = frame.loc[frame["value"].notna(), "obs_date"]
    described["observation_start"] = f"{periods.min():%Y-%m}" if len(periods) else ""
    described["observation_end"] = f"{periods.max():%Y-%m}" if len(periods) else ""
    return described


def _write_atomically(frame: pd.DataFrame, path: Path) -> None:
    """Write beside the target and rename over it, so the target is either the old file or the whole new one."""
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def fetch_all(registry: pd.DataFrame, cache_dir: Path, get=None, sleep=None) -> dict[str, str]:
    """Fetch every series in the registry into `<cache_dir>/<key>.parquet`.

    Returns key to status: `ok`, or the problem. A series that fails keeps whatever cache file it had.
    """
    cache_dir = Path(cache_dir)
    status = {}
    for row in registry.itertuples(index=False):
        try:
            if row.source == "fred":
                frame = fred_vintages(row.code, get=get, sleep=sleep)
            elif row.source == "nyfed_gscpi":
                frame = gscpi_latest(get=get, sleep=sleep)
            elif row.source == "ecb":
                frame = ecb_series(row.code, get=get, sleep=sleep)
            elif row.source == "oecd":
                frame = oecd_series(row.code, get=get, sleep=sleep)
            else:
                raise SourceError(f"unknown source {row.source!r}")
            cache_dir.mkdir(parents=True, exist_ok=True)
            _write_atomically(frame, cache_dir / f"{row.key}.parquet")
        except SourceError as error:
            status[row.key] = str(error)
        except OSError as error:
            status[row.key] = f"cache file for {row.key} could not be written: {error}"
        else:
            status[row.key] = "ok"
    return status


def load_cache(cache_dir: Path) -> dict[str, pd.DataFrame]:
    """Read every cached series, keyed by registry key."""
    return {path.stem: pd.read_parquet(path) for path in sorted(Path(cache_dir).glob("*.parquet"))}
