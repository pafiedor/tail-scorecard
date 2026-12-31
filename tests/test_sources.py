import datetime as dt
import io
import math
import zipfile

import pandas as pd
import pytest
import requests

from tail_scorecard import __version__, sources

OPEN_END = pd.Timestamp("2262-01-01")
COLUMNS = ["obs_date", "value", "realtime_start", "realtime_end"]


class FakeResponse:
    def __init__(self, status_code=200, payload=None, content=b""):
        self.status_code = status_code
        self._payload = payload
        self.content = content

    def json(self):
        if self._payload is None:
            raise ValueError("no JSON")
        return self._payload


class FakeGet:
    """Returns the queued responses in order; an exception in the queue is raised. Records every call."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, url, params):
        self.calls.append((url, dict(params or {})))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FakeSleep:
    def __init__(self):
        self.calls = []

    def __call__(self, seconds):
        self.calls.append(seconds)


def obs(date, value, start, end):
    return {"realtime_start": start, "realtime_end": end, "date": date, "value": value}


def page(observations, count=None, offset=0, limit=100000):
    count = len(observations) if count is None else count
    return FakeResponse(200, {"count": count, "offset": offset, "limit": limit, "observations": observations})


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", "SECRET123")
    return "SECRET123"


def test_vintages_parse_dates_values_and_open_end(key):
    get = FakeGet(
        page(
            [
                obs("2020-01-01", "100.0", "2020-02-14", "2020-03-12"),
                obs("2020-01-01", "101.0", "2020-03-13", "9999-12-31"),
            ]
        )
    )
    frame = sources.fred_vintages("ABC", get=get)

    assert list(frame.columns) == COLUMNS
    assert len(frame) == 2
    assert list(frame["obs_date"]) == [pd.Timestamp("2020-01-01")] * 2
    assert list(frame["value"]) == [100.0, 101.0]
    assert frame["value"].dtype == float
    assert list(frame["realtime_start"]) == [pd.Timestamp("2020-02-14"), pd.Timestamp("2020-03-13")]
    assert list(frame["realtime_end"]) == [pd.Timestamp("2020-03-12"), OPEN_END]
    for column in ("obs_date", "realtime_start", "realtime_end"):
        assert pd.api.types.is_datetime64_any_dtype(frame[column])

    url, params = get.calls[0]
    assert url == "https://api.stlouisfed.org/fred/series/observations"
    assert params == {
        "series_id": "ABC",
        "api_key": key,
        "file_type": "json",
        "realtime_start": "1776-07-04",
        "realtime_end": "9999-12-31",
        "limit": 100000,
        "offset": 0,
    }


def test_missing_value_becomes_nan(key):
    get = FakeGet(
        page(
            [
                obs("2020-01-01", ".", "2020-02-14", "9999-12-31"),
                obs("2020-02-01", "3.5", "2020-03-13", "9999-12-31"),
            ]
        )
    )
    frame = sources.fred_vintages("ABC", get=get)
    assert math.isnan(frame["value"].iloc[0])
    assert frame["value"].iloc[1] == 3.5


def test_paging_collects_every_page(key):
    def rows(first_month, n):
        months = pd.date_range(first_month, periods=n, freq="MS")
        return [obs(m.strftime("%Y-%m-%d"), str(float(i)), "2020-02-14", "9999-12-31") for i, m in enumerate(months)]

    get = FakeGet(
        page(rows("2000-01-01", 3), count=250000, offset=0),
        page(rows("2001-01-01", 3), count=250000, offset=100000),
        page(rows("2002-01-01", 2), count=250000, offset=200000),
    )
    frame = sources.fred_vintages("ABC", get=get)

    assert len(get.calls) == 3
    assert [params["offset"] for _, params in get.calls] == [0, 100000, 200000]
    assert all(params["limit"] == 100000 for _, params in get.calls)
    assert len(frame) == 8
    assert frame["obs_date"].iloc[-1] == pd.Timestamp("2002-02-01")


def test_metadata_returns_the_series_entry(key):
    entry = {
        "id": "ABC",
        "title": "A title",
        "frequency": "Monthly",
        "units": "Index",
        "observation_end": "2026-11-01",
    }
    get = FakeGet(FakeResponse(200, {"realtime_start": "2026-12-19", "realtime_end": "2026-12-19", "seriess": [entry]}))
    assert sources.fred_metadata("ABC", get=get) == entry
    url, params = get.calls[0]
    assert url == "https://api.stlouisfed.org/fred/series"
    assert params == {"series_id": "ABC", "api_key": key, "file_type": "json"}


def test_missing_key_raises_without_echoing_anything(monkeypatch):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    get = FakeGet()
    with pytest.raises(sources.SourceError) as caught:
        sources.fred_vintages("ABC", get=get)
    assert "FRED_API_KEY" in str(caught.value)
    assert "\n" not in str(caught.value)
    assert get.calls == []


def test_rejected_key_message_does_not_contain_the_key(key):
    payload = {"error_code": 400, "error_message": "Bad Request.  The value for variable api_key is not registered."}
    get = FakeGet(FakeResponse(400, payload))
    sleep = FakeSleep()
    with pytest.raises(sources.SourceError) as caught:
        sources.fred_vintages("ABC", get=get, sleep=sleep)
    message = str(caught.value)
    assert "SECRET123" not in message
    assert "FRED_API_KEY" in message
    assert "400" in message
    assert "\n" not in message
    assert len(get.calls) == 1
    assert sleep.calls == []


def test_error_message_echoing_the_key_is_scrubbed(key):
    payload = {"error_code": 400, "error_message": "Bad Request. api_key=SECRET123 is not registered."}
    with pytest.raises(sources.SourceError) as caught:
        sources.fred_vintages("ABC", get=FakeGet(FakeResponse(400, payload)))
    assert "SECRET123" not in str(caught.value)


def test_rate_limit_is_retried(key):
    get = FakeGet(
        FakeResponse(429, {"error_code": 429, "error_message": "Too Many Requests."}),
        FakeResponse(429, {"error_code": 429, "error_message": "Too Many Requests."}),
        page([obs("2020-01-01", "1.0", "2020-02-14", "9999-12-31")]),
    )
    sleep = FakeSleep()
    frame = sources.fred_vintages("ABC", get=get, sleep=sleep)
    assert len(frame) == 1
    assert len(get.calls) == 3
    assert len(sleep.calls) == 2
    assert sleep.calls[1] > sleep.calls[0] > 0


def test_retries_stop_and_the_error_does_not_contain_the_key(key):
    failure = requests.ConnectionError("failed: https://api.stlouisfed.org/fred/series?api_key=SECRET123&x=1")
    get = FakeGet(*[failure] * sources.MAX_ATTEMPTS)
    sleep = FakeSleep()
    with pytest.raises(sources.SourceError) as caught:
        sources.fred_vintages("ABC", get=get, sleep=sleep)
    assert "SECRET123" not in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__
    assert len(get.calls) == sources.MAX_ATTEMPTS
    assert len(sleep.calls) == sources.MAX_ATTEMPTS - 1


def registry_frame(*rows):
    return pd.DataFrame(rows, columns=["key", "source", "code"])


def test_fetch_all_writes_a_cache_that_load_cache_reads_back(key, tmp_path):
    cache = tmp_path / "cache"
    get = FakeGet(page([obs("2020-01-01", ".", "2020-02-14", "2020-03-12")]))
    status = sources.fetch_all(registry_frame(("target_a", "fred", "ABC")), cache, get=get)

    assert status == {"target_a": "ok"}
    assert sorted(p.name for p in cache.iterdir()) == ["target_a.parquet"]
    loaded = sources.load_cache(cache)
    assert list(loaded) == ["target_a"]
    again = FakeGet(page([obs("2020-01-01", ".", "2020-02-14", "2020-03-12")]))
    pd.testing.assert_frame_equal(loaded["target_a"], sources.fred_vintages("ABC", get=again))


def test_failed_fetch_leaves_the_cache_unchanged(key, tmp_path):
    existing = tmp_path / "target_a.parquet"
    existing.write_bytes(b"the previous cache file")
    failure = requests.ConnectionError("failed: https://api.stlouisfed.org/fred/series?api_key=SECRET123")
    get = FakeGet(
        page([obs("2020-01-01", "1.0", "2020-02-14", "9999-12-31")], count=200000),
        *[failure] * sources.MAX_ATTEMPTS,
        page([obs("2020-01-01", "2.0", "2020-02-14", "9999-12-31")]),
    )
    registry = registry_frame(("target_a", "fred", "ABC"), ("target_b", "fred", "DEF"))
    status = sources.fetch_all(registry, tmp_path, get=get, sleep=FakeSleep())

    assert existing.read_bytes() == b"the previous cache file"
    assert status["target_b"] == "ok"
    assert status["target_a"] != "ok"
    assert "ABC" in status["target_a"]
    assert "SECRET123" not in status["target_a"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["target_a.parquet", "target_b.parquet"]


def test_failed_write_leaves_the_cache_unchanged(key, tmp_path, monkeypatch):
    existing = tmp_path / "target_a.parquet"
    existing.write_bytes(b"the previous cache file")

    def broken_write(self, path, *args, **kwargs):
        with open(path, "wb") as f:
            f.write(b"half")
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", broken_write)
    get = FakeGet(page([obs("2020-01-01", "1.0", "2020-02-14", "9999-12-31")]))
    status = sources.fetch_all(registry_frame(("target_a", "fred", "ABC")), tmp_path, get=get)

    assert existing.read_bytes() == b"the previous cache file"
    assert "disk full" in status["target_a"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["target_a.parquet"]


def test_unknown_source_is_reported(tmp_path):
    status = sources.fetch_all(registry_frame(("x", "elsewhere", "")), tmp_path, get=FakeGet())
    assert "elsewhere" in status["x"]
    assert list(tmp_path.iterdir()) == []


def test_load_cache_of_a_missing_directory_is_empty(tmp_path):
    assert sources.load_cache(tmp_path / "absent") == {}


# --- supply-chain index -------------------------------------------------------------------------------------------


def test_gscpi_rows_are_found_by_content_not_position():
    rows = [
        ["A note about the index", "", "", ""],
        ["", "", "", ""],
        ["", "Date", "comment", "GSCPI"],
        ["", dt.date(1998, 1, 31), "first", -0.5],
        ["", dt.datetime(1998, 2, 28), "", 0.25],
        ["", "31-Mar-1998", "", 1],
        ["", dt.date(1998, 4, 30), "", "#N/A"],
        ["", "", "", 7.0],
    ]
    frame = sources._gscpi_frame(
        [("notes", [["text only"], ["more text"]]), ("data", rows)], pd.Timestamp("2026-12-19")
    )

    assert list(frame.columns) == COLUMNS
    assert list(frame["obs_date"]) == [
        pd.Timestamp("1998-01-01"),
        pd.Timestamp("1998-02-01"),
        pd.Timestamp("1998-03-01"),
    ]
    assert list(frame["value"]) == [-0.5, 0.25, 1.0]
    assert frame["value"].dtype == float
    assert set(frame["realtime_start"]) == {pd.Timestamp("2026-12-19")}
    assert set(frame["realtime_end"]) == {OPEN_END}


def test_gscpi_without_a_date_and_index_column_raises():
    with pytest.raises(sources.SourceError):
        sources._gscpi_frame([("notes", [["text only", 1.0], ["more text", 2.0]])], pd.Timestamp("2026-12-19"))


def xlsx_bytes(cells):
    """A minimal workbook with one sheet. `cells` maps a reference such as 'B3' to a str, float or date."""
    epoch = dt.date(1899, 12, 30)
    by_row = {}
    for ref, value in cells.items():
        if isinstance(value, dt.date):
            xml = f'<c r="{ref}" s="1"><v>{(value - epoch).days}</v></c>'
        elif isinstance(value, str):
            xml = f'<c r="{ref}" t="inlineStr"><is><t>{value}</t></is></c>'
        else:
            xml = f'<c r="{ref}"><v>{value}</v></c>'
        by_row.setdefault(int(ref[1:]), []).append(xml)
    sheet_rows = "".join(f'<row r="{n}">{"".join(by_row[n])}</row>' for n in sorted(by_row))
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    pkg = "http://schemas.openxmlformats.org/package/2006"
    ct = "application/vnd.openxmlformats-officedocument.spreadsheetml"
    files = {
        "[Content_Types].xml": (
            f'<Types xmlns="{pkg}/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            f'<Override PartName="/xl/workbook.xml" ContentType="{ct}.sheet.main+xml"/>'
            f'<Override PartName="/xl/worksheets/sheet1.xml" ContentType="{ct}.worksheet+xml"/>'
            f'<Override PartName="/xl/styles.xml" ContentType="{ct}.styles+xml"/>'
            "</Types>"
        ),
        "_rels/.rels": (
            f'<Relationships xmlns="{pkg}/relationships">'
            f'<Relationship Id="rId1" Type="{rel}/officeDocument" Target="xl/workbook.xml"/>'
            "</Relationships>"
        ),
        "xl/workbook.xml": (
            f'<workbook xmlns="{main}" xmlns:r="{rel}">'
            '<sheets><sheet name="GSCPI Monthly Data" sheetId="1" r:id="rId1"/></sheets></workbook>'
        ),
        "xl/_rels/workbook.xml.rels": (
            f'<Relationships xmlns="{pkg}/relationships">'
            f'<Relationship Id="rId1" Type="{rel}/worksheet" Target="worksheets/sheet1.xml"/>'
            f'<Relationship Id="rId2" Type="{rel}/styles" Target="styles.xml"/>'
            "</Relationships>"
        ),
        "xl/styles.xml": (
            f'<styleSheet xmlns="{main}">'
            '<fonts count="1"><font/></fonts><fills count="1"><fill/></fills><borders count="1"><border/></borders>'
            '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
            '<cellXfs count="2"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
            '<xf numFmtId="14" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/></cellXfs>'
            "</styleSheet>"
        ),
        "xl/worksheets/sheet1.xml": f'<worksheet xmlns="{main}"><sheetData>{sheet_rows}</sheetData></worksheet>',
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, '<?xml version="1.0" encoding="UTF-8"?>' + text)
    return buffer.getvalue()


def test_gscpi_latest_reads_the_workbook_and_stamps_the_fetch_date():
    cells = {"A1": "Global Supply Chain Pressure Index", "B3": "Date", "C3": "GSCPI"}
    months = pd.date_range("1998-01-31", periods=14, freq="ME")
    for i, month in enumerate(months):
        cells[f"B{4 + i}"] = month.date()
        cells[f"C{4 + i}"] = i / 4 - 1
    get = FakeGet(FakeResponse(200, content=xlsx_bytes(cells)))

    before = pd.Timestamp.today().normalize()
    frame = sources.gscpi_latest(get=get)
    after = pd.Timestamp.today().normalize()

    assert list(frame.columns) == COLUMNS
    assert list(frame["obs_date"]) == list(pd.date_range("1998-01-01", periods=14, freq="MS"))
    assert list(frame["value"]) == [i / 4 - 1 for i in range(14)]
    assert frame["realtime_start"].nunique() == 1
    assert before <= frame["realtime_start"].iloc[0] <= after
    assert set(frame["realtime_end"]) == {OPEN_END}
    url, params = get.calls[0]
    assert url == "https://www.newyorkfed.org/medialibrary/research/interactives/gscpi/downloads/gscpi_data.xlsx"
    assert "api_key" not in params


def test_gscpi_that_is_not_a_workbook_raises_source_error():
    with pytest.raises(sources.SourceError):
        sources.gscpi_latest(get=FakeGet(FakeResponse(200, content=b"<html>not a workbook</html>")))


def test_fetch_all_uses_the_supply_chain_source_without_a_key(monkeypatch, tmp_path):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    cells = {"A1": "Date", "B1": "GSCPI"}
    for i, month in enumerate(pd.date_range("1998-01-31", periods=3, freq="ME")):
        cells[f"A{2 + i}"] = month.date()
        cells[f"B{2 + i}"] = float(i)
    get = FakeGet(FakeResponse(200, content=xlsx_bytes(cells)))
    status = sources.fetch_all(registry_frame(("supply_chain", "nyfed_gscpi", "")), tmp_path, get=get)
    assert status == {"supply_chain": "ok"}
    assert len(sources.load_cache(tmp_path)["supply_chain"]) == 3


# --- FRED search --------------------------------------------------------------------------------------------------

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


def test_fred_search_returns_one_row_per_series_in_the_order_of_the_answer(key):
    found = [{**{column: f"{column} {n}" for column in SEARCH_COLUMNS}, "popularity": n} for n in (2, 1)]
    get = FakeGet(FakeResponse(200, {"count": 2, "seriess": found}))
    frame = sources.fred_search("credit to households", limit=5, get=get)

    assert list(frame.columns) == SEARCH_COLUMNS
    assert list(frame["id"]) == ["id 2", "id 1"]
    assert list(frame["last_updated"]) == ["last_updated 2", "last_updated 1"]
    url, params = get.calls[0]
    assert url == "https://api.stlouisfed.org/fred/series/search"
    assert params == {"search_text": "credit to households", "api_key": key, "file_type": "json", "limit": 5}


def test_fred_search_that_finds_nothing_is_an_empty_table(key):
    get = FakeGet(FakeResponse(200, {"count": 0, "seriess": []}))
    frame = sources.fred_search("nothing", get=get)
    assert list(frame.columns) == SEARCH_COLUMNS
    assert frame.empty
    assert get.calls[0][1]["limit"] == 20


@pytest.mark.parametrize("payload", [{"count": 1}, {"seriess": [{"id": "ABC"}]}])
def test_fred_search_answer_without_the_expected_fields_raises_source_error(key, payload):
    with pytest.raises(sources.SourceError):
        sources.fred_search("credit", get=FakeGet(FakeResponse(200, payload)))


def test_fred_search_never_prints_the_key(key, capsys):
    refused = {"error_code": 400, "error_message": "Bad Request. api_key=SECRET123 is not registered."}
    failure = requests.ConnectionError("failed: https://api.stlouisfed.org/fred/series/search?api_key=SECRET123&x=1")
    for get in (FakeGet(FakeResponse(400, refused)), FakeGet(*[failure] * sources.MAX_ATTEMPTS)):
        with pytest.raises(sources.SourceError) as caught:
            sources.fred_search("credit", get=get, sleep=FakeSleep())
        assert "SECRET123" not in str(caught.value)
        assert caught.value.__suppress_context__ or caught.value.__context__ is None
    printed = capsys.readouterr()
    assert "SECRET123" not in printed.out + printed.err


# --- ECB data service ---------------------------------------------------------------------------------------------


def ecb_csv(*observations):
    lines = ["KEY,FREQ,TIME_PERIOD,OBS_VALUE,TITLE", *(f'K,M,{p},{v},"a, title"' for p, v in observations)]
    return FakeResponse(200, content="\r\n".join(lines).encode())


def test_ecb_series_is_one_vintage_dated_the_fetch_day(monkeypatch):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    get = FakeGet(ecb_csv(("2020-01", "0.125"), ("2020-02", ""), ("2020-03", "NaN"), ("2020-04", "1E-2")))
    before = pd.Timestamp.today().normalize()
    frame = sources.ecb_series("FLOW.M.XX.A", get=get)
    after = pd.Timestamp.today().normalize()

    assert list(frame.columns) == COLUMNS
    assert list(frame["obs_date"]) == list(pd.date_range("2020-01-01", periods=4, freq="MS"))
    assert frame["value"].fillna(-1.0).tolist() == [0.125, -1.0, -1.0, 0.01]
    assert frame["realtime_start"].nunique() == 1
    assert before <= frame["realtime_start"].iloc[0] <= after
    assert set(frame["realtime_end"]) == {OPEN_END}
    for column in ("obs_date", "realtime_start", "realtime_end"):
        assert frame[column].dtype == "datetime64[ns]"
    assert get.calls == [("https://data-api.ecb.europa.eu/service/data/FLOW/M.XX.A", {"format": "csvdata"})]


def test_ecb_quarters_become_the_first_day_of_the_quarter():
    frame = sources.ecb_series("FLOW.Q.XX", get=FakeGet(ecb_csv(("2020-Q1", "1"), ("2020-Q4", "2"))))
    assert list(frame["obs_date"]) == [pd.Timestamp("2020-01-01"), pd.Timestamp("2020-10-01")]


@pytest.mark.parametrize(
    "response",
    [
        FakeResponse(200, content=b""),
        FakeResponse(200, content=b"<html>not a table</html>"),
        FakeResponse(200, content=b"\xff\xfe\x00"),
        ecb_csv(),
        ecb_csv(("2020-01-15", "1")),
        ecb_csv(("2020-13", "1")),
        ecb_csv(("2020-01", "high")),
        ecb_csv(("2020-01", "1"), ("2020-01", "2")),
    ],
    ids=["empty", "html", "bytes", "no rows", "a day", "month 13", "not a number", "two series"],
)
def test_ecb_answer_that_is_not_one_series_raises_source_error(response):
    with pytest.raises(sources.SourceError) as caught:
        sources.ecb_series("FLOW.M.XX", get=FakeGet(response))
    assert "FLOW.M.XX" in str(caught.value)
    assert "\n" not in str(caught.value)


@pytest.mark.parametrize("code", ["", "FLOW", "FLOW.", ".M.XX"])
def test_ecb_key_without_a_dataflow_and_a_rest_is_refused_before_any_request(code):
    get = FakeGet()
    with pytest.raises(sources.SourceError):
        sources.ecb_series(code, get=get)
    assert get.calls == []


def test_ecb_series_is_retried_on_a_server_error():
    sleep = FakeSleep()
    frame = sources.ecb_series("FLOW.M.XX", get=FakeGet(FakeResponse(503), ecb_csv(("2020-01", "1"))), sleep=sleep)
    assert len(frame) == 1
    assert len(sleep.calls) == 1


def test_fetch_all_uses_the_ecb_source(tmp_path):
    get = FakeGet(ecb_csv(("2020-01", "1.5")), FakeResponse(404))
    registry = registry_frame(("stress_xx", "ecb", "FLOW.M.XX"), ("stress_yy", "ecb", "FLOW.M.YY"))
    status = sources.fetch_all(registry, tmp_path, get=get)
    assert status["stress_xx"] == "ok"
    assert "404" in status["stress_yy"]
    assert sources.load_cache(tmp_path)["stress_xx"]["value"].tolist() == [1.5]


# --- OECD data service --------------------------------------------------------------------------------------------

OECD_FLOW = "OECD.SDD.NAD,DSD_NAMAIN1@DF_QNA_EXPENDITURE_USD"
OECD_CODE = f"{OECD_FLOW}/Q.Y.AUT.S1.S1.B1GQ._Z._Z._Z.USD_PPP.LR.LA.T0102"
OECD_CELLS = {  # each dimension's column and its label column, in the order of the key
    ("FREQ", "Frequency of observation"): ("Q", "Quarterly"),
    ("ADJUSTMENT", "Adjustment"): ("Y", "Calendar and seasonally adjusted"),
    ("REF_AREA", "Reference area"): ("AUT", "Austria"),
    ("SECTOR", "Institutional sector"): ("S1", "Total economy"),
    ("COUNTERPART_SECTOR", "Counterpart institutional sector"): ("S1", "Total economy"),
    ("TRANSACTION", "Transaction"): ("B1GQ", "Gross domestic product"),
    ("INSTR_ASSET", "Financial instruments and non-financial assets"): ("_Z", "Not applicable"),
    ("ACTIVITY", "Economic activity"): ("_Z", "Not applicable"),
    ("EXPENDITURE", "Expenditure"): ("_Z", "Not applicable"),
    ("UNIT_MEASURE", "Unit of measure"): ("USD_PPP", "US dollars, PPP converted"),
    ("PRICE_BASE", "Price base"): ("LR", "Chain linked volume (rebased)"),
    ("TRANSFORMATION", "Transformation"): ("LA", "Annual levels"),
    ("TABLE_IDENTIFIER", "Table identifier"): ("T0102", "Table 0102 - GDP identity from the expenditure side"),
}
OECD_DIMENSIONS = [column for column, _ in OECD_CELLS]


def oecd_csv(*observations, last_row=None, without=()):
    """An answer of the OECD: made-up values; `last_row` replaces cells of the last row, `without` drops columns."""
    rows = []
    for period, value in observations:
        row = {"STRUCTURE": "DATAFLOW", "STRUCTURE_NAME": "Quarterly GDP, US Dollars"}
        for columns, cells in OECD_CELLS.items():
            row.update(zip(columns, cells, strict=True))
        rows.append({**row, "TIME_PERIOD": period, "Time period": "", "OBS_VALUE": value, "Observation value": ""})
    if last_row:
        rows[-1].update(last_row)
    header = ["STRUCTURE", "STRUCTURE_NAME", *(name for pair in OECD_CELLS for name in pair)]
    header += ["TIME_PERIOD", "Time period", "OBS_VALUE", "Observation value"]
    table = pd.DataFrame(rows, columns=header).drop(columns=list(without))
    return FakeResponse(200, content=table.to_csv(index=False).encode())


def test_oecd_series_is_one_vintage_dated_the_fetch_day_in_time_order(monkeypatch):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    get = FakeGet(oecd_csv(("2020-Q4", "103.5"), ("2020-Q1", "100"), ("2020-Q3", ""), ("2020-Q2", "NaN")))
    before = pd.Timestamp.today().normalize()
    frame = sources.oecd_series(OECD_CODE, get=get)
    after = pd.Timestamp.today().normalize()

    assert list(frame.columns) == COLUMNS and list(frame.index) == [0, 1, 2, 3]
    assert list(frame["obs_date"]) == list(pd.date_range("2020-01-01", periods=4, freq="QS"))
    assert frame["value"].fillna(-1.0).tolist() == [100.0, -1.0, -1.0, 103.5]
    assert frame["realtime_start"].nunique() == 1
    assert before <= frame["realtime_start"].iloc[0] <= after
    assert set(frame["realtime_end"]) == {OPEN_END}
    for column in ("obs_date", "realtime_start", "realtime_end"):
        assert frame[column].dtype == "datetime64[ns]"
    url = (
        "https://sdmx.oecd.org/public/rest/data/OECD.SDD.NAD,DSD_NAMAIN1@DF_QNA_EXPENDITURE_USD,/"
        "Q.Y.AUT.S1.S1.B1GQ._Z._Z._Z.USD_PPP.LR.LA.T0102"
    )
    assert get.calls == [(url, {"format": "csvfilewithlabels"})]


def test_oecd_description_comes_from_one_download():
    get = FakeGet(oecd_csv(("2020-Q4", ""), ("2020-Q3", "101"), ("2019-Q4", "99"), ("2019-Q3", "")))
    assert sources.oecd_description(OECD_CODE, get=get) == {
        "title": "Gross domestic product, Austria",
        "units": "US dollars, PPP converted, Chain linked volume (rebased)",
        "frequency": "Quarterly",
        "seasonal_adjustment": "Calendar and seasonally adjusted",
        "observation_start": "2019-10",
        "observation_end": "2020-07",
    }
    assert len(get.calls) == 1


def test_oecd_description_of_a_series_without_a_value_has_no_periods():
    described = sources.oecd_description(OECD_CODE, get=FakeGet(oecd_csv(("2020-Q4", ""))))
    assert (described["observation_start"], described["observation_end"]) == ("", "")


def test_oecd_description_without_a_label_column_raises_source_error():
    with pytest.raises(sources.SourceError, match="no column 'Price base'"):
        sources.oecd_description(OECD_CODE, get=FakeGet(oecd_csv(("2020-Q1", "1"), without=["Price base"])))


@pytest.mark.parametrize("read", ["oecd_series", "oecd_description"])
@pytest.mark.parametrize(
    "response",
    [
        FakeResponse(200, content=b""),
        FakeResponse(200, content=b"<html>not a table</html>"),
        FakeResponse(200, content=b"\xff\xfe\x00"),
        oecd_csv(),
        oecd_csv(("2020-01-15", "1")),
        oecd_csv(("2020", "1")),
        oecd_csv(("2020-Q5", "1")),
        oecd_csv(("2020-Q1", "high")),
        oecd_csv(("2020-Q1", "1"), ("2020-Q1", "2")),
        oecd_csv(("2020-Q1", "1"), without=["PRICE_BASE"]),
        FakeResponse(404),
    ],
    ids=["empty", "html", "bytes", "no rows", "a day", "a year", "quarter 5", "text", "twice", "no column", "404"],
)
def test_oecd_answer_that_is_not_one_series_raises_source_error(read, response):
    with pytest.raises(sources.SourceError) as caught:
        getattr(sources, read)(OECD_CODE, get=FakeGet(response))
    assert OECD_CODE in str(caught.value)
    assert "\n" not in str(caught.value)


@pytest.mark.parametrize("read", ["oecd_series", "oecd_description"])
@pytest.mark.parametrize("dimension", OECD_DIMENSIONS)
def test_oecd_dimension_that_is_not_the_one_asked_for_is_named_on_any_row(read, dimension):
    asked = dict(zip(OECD_DIMENSIONS, OECD_CODE.split("/")[1].split("."), strict=True))[dimension]
    get = FakeGet(oecd_csv(("2020-Q1", "1"), ("2020-Q2", "2"), last_row={dimension: "OTHER"}))
    with pytest.raises(sources.SourceError) as caught:
        getattr(sources, read)(OECD_CODE, get=get)
    assert f"{dimension} is 'OTHER', not {asked!r}" in str(caught.value)


OECD_KEY = OECD_CODE.split("/")[1]


@pytest.mark.parametrize(
    "code",
    [
        "",
        OECD_FLOW,
        f"{OECD_FLOW}/",
        OECD_KEY,
        f"OECD.SDD.NAD/{OECD_KEY}",
        f",DSD_NAMAIN1@DF_QNA_EXPENDITURE_USD/{OECD_KEY}",
        f"OECD.SDD.NAD,/{OECD_KEY}",
        f"{OECD_FLOW},/{OECD_KEY}",
        f"{OECD_FLOW},1.1/{OECD_KEY}",
        f"{OECD_CODE}/more",
        f"{OECD_CODE}?startPeriod=2000",
        f"{OECD_CODE}\n",
        f"{OECD_CODE}.X",
        OECD_CODE.removesuffix(".T0102"),
        OECD_CODE.replace(".AUT.", ".."),
        OECD_CODE.replace(".AUT.", ".AUT+BEL."),
        OECD_CODE.replace(".AUT.", ".*."),
        OECD_CODE.removesuffix("T0102"),
    ],
)
def test_oecd_code_that_does_not_name_one_series_is_refused_before_any_request(code):
    get = FakeGet()
    for read in (sources.oecd_series, sources.oecd_description):
        with pytest.raises(sources.SourceError) as caught:
            read(code, get=get)
        assert "\n" not in str(caught.value)
    assert get.calls == []


def test_oecd_rate_limit_is_retried_with_back_off():
    sleep = FakeSleep()
    get = FakeGet(FakeResponse(429), FakeResponse(429), oecd_csv(("2020-Q1", "1")))
    assert len(sources.oecd_series(OECD_CODE, get=get, sleep=sleep)) == 1
    assert len(sleep.calls) == 2 and sleep.calls[0] < sleep.calls[1]


def test_fetch_all_uses_the_oecd_source_with_one_request_a_series(tmp_path):
    get = FakeGet(oecd_csv(("2020-Q1", "1.5")), oecd_csv(("2020-Q1", "1.5")))
    registry = registry_frame(("gdp_at", "oecd", OECD_CODE), ("gdp_be", "oecd", OECD_CODE.replace("AUT", "BEL")))
    status = sources.fetch_all(registry, tmp_path, get=get)
    assert status["gdp_at"] == "ok"
    assert "REF_AREA is 'AUT', not 'BEL'" in status["gdp_be"]
    assert len(get.calls) == 2
    assert list(sources.load_cache(tmp_path)) == ["gdp_at"]


# --- default transport --------------------------------------------------------------------------------------------


def test_default_get_sends_the_user_agent_and_a_timeout(monkeypatch):
    seen = {}

    def fake_requests_get(url, params=None, headers=None, timeout=None):
        seen.update(url=url, params=params, headers=headers, timeout=timeout)
        return "response"

    monkeypatch.setattr(requests, "get", fake_requests_get)
    monkeypatch.delenv("TAIL_SCORECARD_USER_AGENT", raising=False)
    assert sources._default_get("https://example.org/x", {"a": 1}) == "response"
    assert seen["headers"] == {
        "User-Agent": f"tail-scorecard/{__version__} (+https://github.com/pafiedor/tail-scorecard)"
    }
    assert seen["timeout"] == 60
    assert seen["params"] == {"a": 1}

    monkeypatch.setenv("TAIL_SCORECARD_USER_AGENT", "my-agent/1")
    sources._default_get("https://example.org/x", None)
    assert seen["headers"] == {"User-Agent": "my-agent/1"}


def test_rejected_key_is_its_own_kind_of_source_error(key):
    payload = {"error_code": 400, "error_message": "Bad Request.  The value for variable api_key is not registered."}
    with pytest.raises(sources.KeyRejected):
        sources.fred_metadata("ABC", get=FakeGet(FakeResponse(400, payload)))
    assert issubclass(sources.KeyRejected, sources.SourceError)


def test_a_series_that_does_not_exist_is_not_a_rejected_key(key):
    payload = {"error_code": 400, "error_message": "Bad Request.  The series does not exist."}
    with pytest.raises(sources.SourceError) as caught:
        sources.fred_metadata("ABC", get=FakeGet(FakeResponse(400, payload)))
    assert not isinstance(caught.value, sources.KeyRejected)
