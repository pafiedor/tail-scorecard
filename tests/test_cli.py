import dataclasses
import subprocess
from pathlib import Path

import pandas as pd
import pytest
import requests
from synthetic import make_cache

from tail_scorecard import apps, cli, sources
from tail_scorecard.cli import main
from tail_scorecard.registry import load_registry
from tail_scorecard.scoring import SCORECARD_COLUMNS
from tail_scorecard.sources import SourceError
from tail_scorecard.us_costs import commands, same_rows
from tail_scorecard.us_costs.backtest import FORECAST_COLUMNS

RULES = "docs/READING-RULES.md"
README = "# Title\n\n<!-- result:start -->\n<!-- result:end -->\n\nAfter.\n"
FAKE_KEY = "not-a-real-key-0123456789"
GOOD_METADATA = {"frequency": "Monthly", "seasonal_adjustment": "Not Seasonally Adjusted", "observation_start": "X"}


def gscpi_frame(first="1998-01-01", months=24, fetched="2026-12-19"):
    """The supply-chain index in the cache format: one vintage, dated the day it was fetched."""
    return pd.DataFrame(
        {
            "obs_date": pd.date_range(first, periods=months, freq="MS"),
            "value": 0.5,
            "realtime_start": pd.Timestamp(fetched),
            "realtime_end": sources.OPEN_END,
        }
    )[sources.COLUMNS]


@pytest.fixture(autouse=True)
def no_index_download(monkeypatch):
    """No test downloads the supply-chain index: a test that expects a download puts its own fake here."""
    monkeypatch.setattr(commands, "gscpi_latest", lambda: pytest.fail("the supply-chain index was downloaded"))


def git(repo, *args):
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", *identity, *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A git repository with the reading rules written but not committed; the working directory is inside it."""
    root = tmp_path / "repo"
    (root / "docs").mkdir(parents=True)
    (root / RULES).write_text("# Reading rules\n", encoding="utf-8")
    (root / "README.md").write_text(README, encoding="utf-8")
    git(root, "init", "-q")
    monkeypatch.chdir(root)
    return root


def commit_rules(repo):
    git(repo, "add", RULES)
    git(repo, "commit", "-q", "-m", "reading rules")


def one_error_line(capsys):
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert len(err.splitlines()) == 1
    return err


def test_all_runs_end_to_end_on_a_synthetic_cache(repo, capsys):
    commit_rules(repo)
    synthetic = make_cache(months=362)
    data, results = repo / "data", repo / "out"
    data.mkdir()
    names = {"target_a": "ppi_construction_materials", "unrate": "unrate", "oil": "oil", "gscpi": "gscpi"}
    for key, name in names.items():
        synthetic[key].to_parquet(data / f"{name}.parquet", index=False)
    where = ["--data", str(data), "--results", str(results)]

    assert main(["backtest", *where]) == 0
    assert main(["score", *where]) == 0
    assert main(["report", *where]) == 0

    forecasts = pd.read_parquet(data / "forecasts.parquet")
    assert set(forecasts["target"]) == {"ppi_construction_materials"}
    assert forecasts["outcome"].notna().any()
    notes = pd.read_csv(results / "notes.csv")
    assert set(notes["target"]) == set(load_registry().query("role == 'target'")["key"]) - set(forecasts["target"])
    card = pd.read_csv(results / "scorecard.csv")
    assert set(card["model"]) == {"unconditional", "own_history", "signals", "signals_supply", "garch"}
    assert set(card["sample"]) == {"full", "ex_2021_22"}
    for name in ("skill.png", "forecast_vs_outcome.png", "skill_with_and_without_2021_22.png"):
        assert (results / name).stat().st_size > 5000
    readme = (repo / "README.md").read_text(encoding="utf-8")
    assert readme.startswith("# Title\n\n<!-- result:start -->\nOf the 6 comparisons")
    assert readme.endswith("<!-- result:end -->\n\nAfter.\n")
    assert "ppi_construction_materials" in readme
    assert "`cpi_medical` was dropped: not in the cache." in readme
    assert "pseudo-real-time" in readme
    out, err = capsys.readouterr()
    assert err == ""
    assert "cpi_medical" in out  # a dropped target is named when it is dropped


def test_report_leaves_a_readme_without_markers_alone(repo, capsys):
    (repo / "README.md").write_text("# Title\n", encoding="utf-8")
    data, results = repo / "data", repo / "out"
    data.mkdir()
    results.mkdir()
    pd.DataFrame(columns=[*FORECAST_COLUMNS, "outcome"]).to_parquet(data / "forecasts.parquet", index=False)
    where = ["--data", str(data), "--results", str(results)]

    assert main(["score", *where]) == 0
    pd.DataFrame(columns=["target", "note"]).to_csv(results / "notes.csv", index=False)
    assert main(["report", *where]) == 0

    assert (repo / "README.md").read_text(encoding="utf-8") == "# Title\n"
    assert (results / "skill.png").exists()


def hand_results(repo, verdicts):
    """A cache with no forecasts and a scorecard of `signals_supply` rows that read as `verdicts` do."""
    data, results = repo / "data", repo / "out"
    data.mkdir()
    results.mkdir()
    pd.DataFrame(columns=[*FORECAST_COLUMNS, "outcome"]).to_parquet(data / "forecasts.parquet", index=False)
    numbers = {"beats": (0.2, 0.01, 0.1), "does not beat": (-0.2, 0.9, -0.1)}
    rows = []
    for number, verdict in enumerate(verdicts):
        skill, p_value, skill_ex = numbers[verdict]
        shared = {"target": f"t{number}", "family": "property", "horizon": 12, "quantile": 0.9}
        shared.update({"model": "signals_supply", "n_windows": 10, "exceedances": 7})
        full = {"sample": "full", "skill_vs_own_history": skill, "dm_p_vs_own_history": p_value}
        without = {"sample": "ex_2021_22", "skill_vs_own_history": skill_ex, "dm_p_vs_own_history": 0.5}
        rows += [{**shared, **full}, {**shared, **without}]
    pd.DataFrame(rows, columns=SCORECARD_COLUMNS).to_csv(results / "scorecard.csv", index=False)
    pd.DataFrame(columns=["target", "note"]).to_csv(results / "notes.csv", index=False)
    return ["--data", str(data), "--results", str(results)]


def test_report_marks_the_supply_chain_beats_once_the_same_rows_check_is_there(repo):
    where = hand_results(repo, ["beats", "does not beat"])

    assert main(["report", *where]) == 0
    before = (repo / "README.md").read_text(encoding="utf-8")
    (repo / "out" / "same_rows_check.csv").write_text(",".join(same_rows.COLUMNS) + "\n", encoding="utf-8")
    assert main(["report", *where]) == 0
    after = (repo / "README.md").read_text(encoding="utf-8")

    assert "‡" not in before
    marked = [line for line in after.splitlines() if "‡" in line]
    assert len(marked) == 2  # the row that beats, and the footnote
    assert marked[0].startswith("| `t0` ") and "| beats |" in marked[0]
    assert marked[1].startswith("‡ ")
    assert after.replace(" ‡", "").replace("\n\n" + marked[1], "") == before
    assert pd.read_csv(repo / "out" / "scorecard.csv").shape == (4, len(SCORECARD_COLUMNS))


def test_same_rows_writes_the_check_beside_the_scorecard_and_leaves_the_scorecard_alone(repo, capsys):
    """The index starts late here, as the real one does, so only the last few origins have a forecast with it."""
    commit_rules(repo)
    synthetic = make_cache(months=362)
    index = synthetic["gscpi"]
    synthetic["gscpi"] = index[index["obs_date"] >= index["obs_date"].min() + pd.DateOffset(months=232)]
    data, results = repo / "data", repo / "out"
    data.mkdir()
    results.mkdir()
    names = {"target_a": "cpi_medical", "unrate": "unrate", "oil": "oil", "gscpi": "gscpi"}
    for key, name in names.items():
        synthetic[key].to_parquet(data / f"{name}.parquet", index=False)
    shared = {"target": "cpi_medical", "family": "casualty", "horizon": 3, "quantile": 0.9, "sample": "full"}
    card = pd.DataFrame(
        [{**shared, "model": "signals_supply", "skill_vs_own_history": 0.25, "skill_vs_unconditional": -0.5}],
        columns=SCORECARD_COLUMNS,
    )
    card.to_csv(results / "scorecard.csv", index=False)
    scorecard_before = (results / "scorecard.csv").read_bytes()

    assert main(["same-rows", "--data", str(data), "--results", str(results)]) == 0

    check = pd.read_csv(results / "same_rows_check.csv")
    assert list(check.columns) == same_rows.COLUMNS
    assert set(check["target"]) == {"cpi_medical"}
    assert len(check) == 2 * 3 * 3
    three = check[check["horizon"] == 3]
    assert (three["n_origins"] > 0).all() and three["skill"].notna().all()
    assert (check.loc[check["horizon"] == 12, "n_origins"] == 0).all()
    published = three[three["quantile"] == 0.9].set_index("benchmark")["published_skill"]
    assert published["own_history"] == 0.25 and published["unconditional"] == -0.5
    assert pd.isna(published["signals"])
    assert check["published_skill"].notna().sum() == 2
    assert (results / "scorecard.csv").read_bytes() == scorecard_before
    assert not (data / "forecasts.parquet").exists()  # the check keeps no forecasts of its own
    out, err = capsys.readouterr()
    assert "same_rows_check.csv" in out and err == ""


def test_same_rows_refuses_without_committed_reading_rules(repo, capsys):
    assert main(["same-rows", "--data", str(repo / "data"), "--results", str(repo / "out")]) == 2

    assert RULES in one_error_line(capsys)
    assert not (repo / "out").exists()


def test_same_rows_needs_a_cache(repo, capsys):
    commit_rules(repo)

    assert main(["same-rows", "--data", str(repo / "data"), "--results", str(repo / "out")]) == 2

    assert "run fetch first" in one_error_line(capsys)
    assert not (repo / "out").exists()


def test_same_rows_runs_without_a_scorecard(repo):
    commit_rules(repo)
    data, results = repo / "data", repo / "out"
    data.mkdir()
    for key in ("unrate", "oil", "gscpi"):
        make_cache(months=12)[key].to_parquet(data / f"{key}.parquet", index=False)

    assert main(["same-rows", "--data", str(data), "--results", str(results)]) == 0

    check = pd.read_csv(results / "same_rows_check.csv")
    assert list(check.columns) == same_rows.COLUMNS and len(check) == 0  # no target is in this cache


def test_all_runs_same_rows_before_report():
    assert commands.ALL_STEPS.index("same-rows") < commands.ALL_STEPS.index("report")


def test_all_runs_every_step_in_order_and_the_report_last(repo, monkeypatch):
    commit_rules(repo)
    ran = []
    for name in list(commands.COMMANDS):
        if name != "all":
            monkeypatch.setitem(commands.COMMANDS, name, lambda args, name=name: ran.append(name) or 0)

    assert main(["all"]) == 0

    assert ran == ["check-series", "fetch", "backtest", "score", "same-rows", "report"]


@pytest.mark.parametrize("state", ["untracked", "staged", "modified", "deleted"])
def test_backtest_refuses_without_committed_reading_rules(repo, capsys, state):
    if state == "staged":
        git(repo, "add", RULES)
    if state in ("modified", "deleted"):
        commit_rules(repo)
    if state == "modified":
        (repo / RULES).write_text("# Reading rules\n\nA later change of mind.\n", encoding="utf-8")
    if state == "deleted":
        (repo / RULES).unlink()

    assert main(["backtest", "--data", str(repo / "data")]) == 2

    assert RULES in one_error_line(capsys)
    assert not (repo / "results").exists()


def test_backtest_refuses_outside_a_git_repository(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))

    assert main(["backtest"]) == 2

    assert RULES in one_error_line(capsys)


def test_all_checks_the_reading_rules_before_anything_else(repo, monkeypatch, capsys):
    monkeypatch.setattr(commands, "fred_metadata", lambda code: pytest.fail("the network was used"))

    assert main(["all"]) == 2

    assert RULES in one_error_line(capsys)


def test_backtest_needs_a_cache(repo, capsys):
    commit_rules(repo)

    assert main(["backtest", "--data", str(repo / "data")]) == 2

    assert "fetch" in one_error_line(capsys)


def test_backtest_rejects_a_target_the_registry_does_not_have(repo, capsys):
    commit_rules(repo)

    assert main(["backtest", "--targets", "no_such_target"]) == 2

    assert "no_such_target" in one_error_line(capsys)


def test_score_needs_the_forecasts(tmp_path, capsys):
    assert main(["score", "--data", str(tmp_path), "--results", str(tmp_path)]) == 2

    assert "backtest" in one_error_line(capsys)


def test_missing_key_exits_2_with_one_line(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: pytest.fail("the network was used"))

    assert main(["fetch", "--data", str(tmp_path / "data")]) == 2

    assert "FRED_API_KEY" in one_error_line(capsys)
    assert not (tmp_path / "data").exists()


def test_fetch_reports_every_series_and_exits_2_when_one_fails(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FRED_API_KEY", FAKE_KEY)
    statuses = {"unrate": "ok", "oil": "FRED observations for X: HTTP 500", "gscpi": "supply-chain index: HTTP 404"}
    seen = {}

    def fake_fetch_all(registry, cache_dir):
        seen["cache_dir"] = cache_dir
        return statuses

    monkeypatch.setattr(commands, "fetch_all", fake_fetch_all)

    assert main(["fetch", "--data", str(tmp_path / "data")]) == 2

    out, err = capsys.readouterr()
    assert seen["cache_dir"] == tmp_path / "data"
    assert [line.split(": ", 1) for line in out.splitlines()] == [[key, status] for key, status in statuses.items()]
    assert len(err.splitlines()) == 1
    assert "2 of 3" in err and "FRED observations for X: HTTP 500" in err
    assert FAKE_KEY not in out + err


def test_fetch_exits_0_when_every_series_is_fetched(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FRED_API_KEY", FAKE_KEY)
    monkeypatch.setattr(commands, "fetch_all", lambda registry, cache_dir: {"unrate": "ok"})

    assert main(["fetch", "--data", str(tmp_path)]) == 0

    assert capsys.readouterr().err == ""


def test_check_series_prints_and_writes_the_metadata_and_exits_1_on_a_problem(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(commands, "gscpi_latest", gscpi_frame)
    monkeypatch.setenv("FRED_API_KEY", FAKE_KEY)
    fred = load_registry().query("source == 'fred'")
    titles = {row.code: " and ".join(row.title_must_contain.split(";")) for row in fred.itertuples()}
    wrong = fred["code"].iloc[1]

    def fake_metadata(code):
        frequency = "Quarterly" if code == wrong else "Monthly"
        return {**GOOD_METADATA, "title": titles[code], "frequency": frequency, "notes": "long text"}

    monkeypatch.setattr(commands, "fred_metadata", fake_metadata)

    assert main(["check-series", "--data", str(tmp_path / "data"), "--results", str(tmp_path / "out")]) == 1

    checked = pd.read_csv(tmp_path / "out" / "series_checked.csv", keep_default_na=False)
    assert list(checked.columns) == [
        "key",
        "code",
        "title",
        "frequency",
        "seasonal_adjustment",
        "observation_start",
        "result",
        "source_url",
        "fetch_date",
        "observation_end",
    ]
    checked = checked[checked["key"] != "gscpi"]
    assert (checked[["source_url", "fetch_date", "observation_end"]] == "").all().all()
    assert list(checked["code"]) == list(fred["code"])
    assert list(checked["title"]) == [titles[code] for code in fred["code"]]
    assert list(checked["result"] == "ok") == [code != wrong for code in fred["code"]]
    assert "Quarterly" in checked["result"].iloc[1]
    out = capsys.readouterr().out
    for value in (titles[wrong], "Not Seasonally Adjusted", "Quarterly", "ok"):
        assert value in out


def test_check_series_exits_0_when_every_series_is_as_described(tmp_path, monkeypatch):
    monkeypatch.setattr(commands, "gscpi_latest", gscpi_frame)
    monkeypatch.setenv("FRED_API_KEY", FAKE_KEY)
    fred = load_registry().query("source == 'fred'")
    titles = {row.code: " and ".join(row.title_must_contain.split(";")) for row in fred.itertuples()}
    monkeypatch.setattr(commands, "fred_metadata", lambda code: {**GOOD_METADATA, "title": titles[code]})

    assert main(["check-series", "--data", str(tmp_path / "data"), "--results", str(tmp_path)]) == 0


def test_check_series_lists_a_failing_series_and_checks_the_rest(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(commands, "gscpi_latest", gscpi_frame)
    monkeypatch.setenv("FRED_API_KEY", FAKE_KEY)
    fred = load_registry().query("source == 'fred'")
    titles = {row.code: " and ".join(row.title_must_contain.split(";")) for row in fred.itertuples()}
    wrong = fred["code"].iloc[1]
    asked = []

    def fake_metadata(code):
        asked.append(code)
        if code == wrong:
            raise SourceError(f"FRED metadata for {code}: HTTP 400: The series does not exist.")
        return {**GOOD_METADATA, "title": titles[code]}

    monkeypatch.setattr(commands, "fred_metadata", fake_metadata)

    assert main(["check-series", "--data", str(tmp_path / "data"), "--results", str(tmp_path)]) == 1

    assert asked == list(fred["code"])
    checked = pd.read_csv(tmp_path / "series_checked.csv", keep_default_na=False)
    checked = checked[checked["key"] != "gscpi"]
    assert list(checked["code"]) == list(fred["code"])
    failing = checked.iloc[1]
    assert failing["result"] == f"FRED metadata for {wrong}: HTTP 400: The series does not exist."
    assert [failing[field] for field in commands.METADATA_FIELDS] == ["", "", "", ""]
    assert list(checked["result"] == "ok") == [code != wrong for code in fred["code"]]
    out, err = capsys.readouterr()
    assert "The series does not exist" in out
    assert err == ""
    assert FAKE_KEY not in out


def good_fred(monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", FAKE_KEY)
    fred = load_registry().query("source == 'fred'")
    titles = {row.code: " and ".join(row.title_must_contain.split(";")) for row in fred.itertuples()}
    monkeypatch.setattr(commands, "fred_metadata", lambda code: {**GOOD_METADATA, "title": titles[code]})
    return fred


def index_row(path):
    checked = pd.read_csv(path, keep_default_na=False, dtype=str)
    assert list(checked["key"])[-1] == "gscpi" and list(checked["key"]).count("gscpi") == 1
    return checked.iloc[-1]


def test_check_series_lists_the_supply_chain_index_from_the_cache(tmp_path, monkeypatch, capsys):
    """The cached file is the data the scorecard used: its vintage date is the day it was fetched."""
    fred = good_fred(monkeypatch)
    data = tmp_path / "data"
    data.mkdir()
    gscpi_frame(first="1998-01-01", months=30, fetched="2026-11-03").to_parquet(data / "gscpi.parquet", index=False)

    assert main(["check-series", "--data", str(data), "--results", str(tmp_path / "out")]) == 0

    row = index_row(tmp_path / "out" / "series_checked.csv")
    assert row["source_url"] == sources.GSCPI_URL
    assert row["fetch_date"] == "2026-11-03"
    assert row["observation_start"] == "1998-01-01"
    assert row["observation_end"] == "2000-06-01"
    assert row["code"] == ""
    assert row["result"] == "no metadata to check"
    assert len(pd.read_csv(tmp_path / "out" / "series_checked.csv")) == len(fred) + 1
    out = capsys.readouterr().out
    assert sources.GSCPI_URL in out and "2026-11-03" in out


def test_check_series_downloads_the_supply_chain_index_when_it_is_not_cached(tmp_path, monkeypatch):
    good_fred(monkeypatch)
    index = gscpi_frame(first="1997-09-01", months=3, fetched="2026-12-19")
    monkeypatch.setattr(commands, "gscpi_latest", lambda: index)

    assert main(["check-series", "--data", str(tmp_path / "nowhere"), "--results", str(tmp_path)]) == 0

    row = index_row(tmp_path / "series_checked.csv")
    assert (row["fetch_date"], row["observation_start"], row["observation_end"]) == (
        "2026-12-19",
        "1997-09-01",
        "1997-11-01",
    )
    assert not (tmp_path / "nowhere").exists()  # the check stores no data


def test_check_series_leaves_out_months_the_index_has_no_value_for(tmp_path, monkeypatch):
    good_fred(monkeypatch)
    frame = gscpi_frame(first="1998-01-01", months=6)
    frame.loc[[0, 5], "value"] = float("nan")
    monkeypatch.setattr(commands, "gscpi_latest", lambda: frame)

    assert main(["check-series", "--data", str(tmp_path / "nowhere"), "--results", str(tmp_path)]) == 0

    row = index_row(tmp_path / "series_checked.csv")
    assert (row["observation_start"], row["observation_end"]) == ("1998-02-01", "1998-05-01")


def test_check_series_lists_an_index_that_cannot_be_fetched_and_exits_1(tmp_path, monkeypatch, capsys):
    fred = good_fred(monkeypatch)

    def failing():
        raise SourceError("supply-chain index: HTTP 503")

    monkeypatch.setattr(commands, "gscpi_latest", failing)

    assert main(["check-series", "--data", str(tmp_path / "nowhere"), "--results", str(tmp_path)]) == 1

    row = index_row(tmp_path / "series_checked.csv")
    assert row["result"] == "supply-chain index: HTTP 503"
    assert row["source_url"] == sources.GSCPI_URL
    assert (row["fetch_date"], row["observation_start"], row["observation_end"]) == ("", "", "")
    checked = pd.read_csv(tmp_path / "series_checked.csv", keep_default_na=False)
    assert list(checked["result"])[: len(fred)] == ["ok"] * len(fred)
    assert capsys.readouterr().err == ""


def test_check_series_without_a_key_exits_2_with_one_line(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: pytest.fail("the network was used"))

    assert main(["check-series", "--results", str(tmp_path / "out")]) == 2

    assert "FRED_API_KEY" in one_error_line(capsys)
    assert not (tmp_path / "out").exists()


class RejectedKeyResponse:
    status_code = 400

    def json(self):
        return {"error_code": 400, "error_message": "Bad Request.  The value for variable api_key is not registered."}


@pytest.mark.parametrize("command", ["check-series", "all"])
def test_rejected_key_exits_2_with_one_line_and_writes_nothing(repo, monkeypatch, capsys, command):
    commit_rules(repo)
    monkeypatch.setenv("FRED_API_KEY", FAKE_KEY)
    calls = []

    def rejecting_get(url, params):
        calls.append(url)
        return RejectedKeyResponse()

    monkeypatch.setattr(sources, "_default_get", rejecting_get)
    monkeypatch.setattr(commands, "fetch_all", lambda *args: pytest.fail("fetch ran after a rejected key"))

    assert main([command, "--data", str(repo / "data"), "--results", str(repo / "out")]) == 2

    out, err = capsys.readouterr()
    assert "Traceback" not in err
    assert len(err.splitlines()) == 1
    assert "FRED_API_KEY" in err and "rejected" in err
    assert out == ""
    assert FAKE_KEY not in out + err
    assert len(calls) == 1  # the first rejection ends the command
    assert not (repo / "out").exists()


def test_app_defaults_to_us_costs():
    args = cli._parser().parse_args(["score"])
    assert args.app == "us-costs" and args.data == Path("data") and args.results == Path("results")


def test_unknown_app_is_a_usage_error(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--app", "nope", "score"])

    assert "argument --app: invalid choice: 'nope'" in capsys.readouterr().err


def test_app_is_named_before_the_command(tmp_path, capsys):
    assert main(["--app", "us-costs", "score", "--data", str(tmp_path), "--results", str(tmp_path)]) == 2

    assert "backtest" in one_error_line(capsys)


def test_an_application_gives_the_default_directories_and_the_commands():
    application = apps.Application(
        name="other",
        rules="docs/OTHER.md",
        data=Path("data/other"),
        results=Path("results/other"),
        commands={"score": lambda args: 7},
        help={"score": "score it"},
        all_steps=("score",),
    )

    args = cli._parser(application).parse_args(["--app", "us-costs", "score"])

    assert args.data == Path("data/other") and args.results == Path("results/other")
    assert cli._parser(application).parse_args(["score", "--data", "x"]).data == Path("x")
    with pytest.raises(SystemExit):
        cli._parser(application).parse_args(["fetch"])


def test_us_costs_is_the_first_application():
    application = apps.APPLICATIONS["us-costs"]

    assert application.name == "us-costs" and application.rules == RULES
    assert application.data == Path("data") and application.results == Path("results")
    assert application.commands is commands.COMMANDS and application.help is commands.HELP
    assert set(application.help) == set(application.commands)
    assert application.all_steps == commands.ALL_STEPS


def test_the_guard_takes_the_rules_file(repo):
    other = "docs/OTHER-RULES.md"
    (repo / other).write_text("# Other rules\n", encoding="utf-8")
    commit_rules(repo)

    cli.require_reading_rules(RULES)
    with pytest.raises(cli.UsageError, match=other):
        cli.require_reading_rules(other)


@pytest.fixture
def two_applications(monkeypatch, tmp_path):
    """A second application beside us-costs; every command of either one records the application that ran."""
    ran = []

    def recorder(name):
        return lambda args: ran.append((name, args.app, args.data)) or 0

    first = apps.APPLICATIONS["us-costs"]
    monkeypatch.setattr(commands, "COMMANDS", {name: recorder("us-costs") for name in first.commands})
    monkeypatch.setitem(apps.APPLICATIONS, "us-costs", dataclasses.replace(first, commands=commands.COMMANDS))
    second = apps.Application(
        name="second",
        rules="docs/SECOND-RULES.md",
        data=tmp_path / "second-data",
        results=tmp_path / "second-results",
        commands={"fetch": recorder("second")},
        help={"fetch": "fetch"},
        all_steps=("fetch",),
    )
    monkeypatch.setitem(apps.APPLICATIONS, "second", second)
    return ran, second


def test_the_named_application_is_the_one_that_runs(two_applications):
    ran, second = two_applications
    assert main(["--app", "second", "fetch"]) == 0
    assert main(["--app=second", "fetch"]) == 0
    assert main(["fetch"]) == 0
    named = ("second", "second", second.data)
    assert ran == [named, named, ("us-costs", "us-costs", Path("data"))]


@pytest.mark.parametrize("flag", [["--ap", "second"], ["--a=second"], ["--ap=second"], ["--a", "second"]])
def test_a_shortened_app_flag_is_refused_and_nothing_runs(two_applications, capsys, flag):
    ran, _ = two_applications
    with pytest.raises(SystemExit) as stopped:
        main([*flag, "fetch"])
    assert stopped.value.code == 2
    assert ran == []
    assert capsys.readouterr().err.startswith("usage: tail-scorecard")


def test_options_after_the_command_can_still_be_shortened():
    args = cli._parser().parse_args(["score", "--dat", "elsewhere", "--res", "there"])
    assert args.data == Path("elsewhere") and args.results == Path("there")


def test_an_application_names_the_options_of_its_commands():
    def add(parser):
        parser.add_argument("--depth", type=int, default=1)

    application = apps.Application(
        name="other",
        rules="docs/OTHER.md",
        data=Path("data/other"),
        results=Path("results/other"),
        commands={"score": lambda args: 0, "backtest": lambda args: 0},
        help={"score": "score it", "backtest": "run it"},
        all_steps=("backtest", "score"),
        options={"score": add},
    )
    parser = cli._parser(application)

    assert parser.parse_args(["score", "--depth", "3"]).depth == 3
    for refused in (["backtest", "--depth", "3"], ["backtest", "--targets", "x"], ["all", "--depth", "3"]):
        with pytest.raises(SystemExit):
            parser.parse_args(refused)


def test_targets_is_an_option_of_the_us_costs_backtest_alone(capsys):
    parser = cli._parser()
    assert parser.parse_args(["backtest", "--targets", "a", "b"]).targets == ["a", "b"]
    assert parser.parse_args(["backtest"]).targets is None
    assert apps.APPLICATIONS["us-costs"].options is commands.OPTIONS and set(commands.OPTIONS) == {"backtest"}
    for command in ("score", "all"):
        with pytest.raises(SystemExit):
            parser.parse_args([command, "--targets", "a"])
    capsys.readouterr()


def test_all_is_run_by_the_core_from_the_rules_and_the_steps_of_the_application(repo, capsys):
    ran = []
    second = apps.Application(
        name="second",
        rules="docs/SECOND-RULES.md",
        data=repo / "second-data",
        results=repo / "second-results",
        commands={
            name: (lambda args, name=name, code=code: ran.append(name) or code)
            for name, code in (("a", 0), ("b", 3), ("c", 0))
        },
        help={"a": "a", "b": "b", "c": "c"},
        all_steps=("c", "a", "b", "a"),
    )
    apps.APPLICATIONS["second"] = second
    try:
        assert main(["--app", "second", "all"]) == 2
        assert "docs/SECOND-RULES.md" in one_error_line(capsys) and ran == []

        (repo / "docs" / "SECOND-RULES.md").write_text("# Second\n", encoding="utf-8")
        git(repo, "add", "docs/SECOND-RULES.md")
        git(repo, "commit", "-q", "-m", "second rules")
        assert main(["--app", "second", "all"]) == 3
        assert ran == ["c", "a", "b"]  # in the order of the steps, stopping at the first that fails
    finally:
        del apps.APPLICATIONS["second"]


def test_the_help_of_all_names_the_steps(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    assert "check-series, fetch, backtest, score, same-rows and report, stopping at the first that fails" in " ".join(
        capsys.readouterr().out.split()
    )
