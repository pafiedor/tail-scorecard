import subprocess

import pandas as pd
import pytest
import requests
from synthetic import make_cache

from tail_scorecard import cli, sources
from tail_scorecard.backtest import FORECAST_COLUMNS
from tail_scorecard.cli import main
from tail_scorecard.registry import load_registry
from tail_scorecard.sources import SourceError

RULES = "docs/READING-RULES.md"
README = "# Title\n\n<!-- result:start -->\n<!-- result:end -->\n\nAfter.\n"
FAKE_KEY = "not-a-real-key-0123456789"
GOOD_METADATA = {"frequency": "Monthly", "seasonal_adjustment": "Not Seasonally Adjusted", "observation_start": "X"}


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
    assert readme.startswith("# Title\n\n<!-- result:start -->\n|")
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
    monkeypatch.setattr(cli, "fred_metadata", lambda code: pytest.fail("the network was used"))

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

    monkeypatch.setattr(cli, "fetch_all", fake_fetch_all)

    assert main(["fetch", "--data", str(tmp_path / "data")]) == 2

    out, err = capsys.readouterr()
    assert seen["cache_dir"] == tmp_path / "data"
    assert [line.split(": ", 1) for line in out.splitlines()] == [[key, status] for key, status in statuses.items()]
    assert len(err.splitlines()) == 1
    assert "2 of 3" in err and "FRED observations for X: HTTP 500" in err
    assert FAKE_KEY not in out + err


def test_fetch_exits_0_when_every_series_is_fetched(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FRED_API_KEY", FAKE_KEY)
    monkeypatch.setattr(cli, "fetch_all", lambda registry, cache_dir: {"unrate": "ok"})

    assert main(["fetch", "--data", str(tmp_path)]) == 0

    assert capsys.readouterr().err == ""


def test_check_series_prints_and_writes_the_metadata_and_exits_1_on_a_problem(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FRED_API_KEY", FAKE_KEY)
    fred = load_registry().query("source == 'fred'")
    titles = {row.code: " and ".join(row.title_must_contain.split(";")) for row in fred.itertuples()}
    wrong = fred["code"].iloc[1]

    def fake_metadata(code):
        frequency = "Quarterly" if code == wrong else "Monthly"
        return {**GOOD_METADATA, "title": titles[code], "frequency": frequency, "notes": "long text"}

    monkeypatch.setattr(cli, "fred_metadata", fake_metadata)

    assert main(["check-series", "--results", str(tmp_path / "out")]) == 1

    checked = pd.read_csv(tmp_path / "out" / "series_checked.csv", keep_default_na=False)
    assert list(checked.columns) == [
        "key",
        "code",
        "title",
        "frequency",
        "seasonal_adjustment",
        "observation_start",
        "result",
    ]
    assert list(checked["code"]) == list(fred["code"])
    assert list(checked["title"]) == [titles[code] for code in fred["code"]]
    assert list(checked["result"] == "ok") == [code != wrong for code in fred["code"]]
    assert "Quarterly" in checked["result"].iloc[1]
    out = capsys.readouterr().out
    for value in (titles[wrong], "Not Seasonally Adjusted", "Quarterly", "ok"):
        assert value in out


def test_check_series_exits_0_when_every_series_is_as_described(tmp_path, monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", FAKE_KEY)
    fred = load_registry().query("source == 'fred'")
    titles = {row.code: " and ".join(row.title_must_contain.split(";")) for row in fred.itertuples()}
    monkeypatch.setattr(cli, "fred_metadata", lambda code: {**GOOD_METADATA, "title": titles[code]})

    assert main(["check-series", "--results", str(tmp_path)]) == 0


def test_check_series_lists_a_failing_series_and_checks_the_rest(tmp_path, monkeypatch, capsys):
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

    monkeypatch.setattr(cli, "fred_metadata", fake_metadata)

    assert main(["check-series", "--results", str(tmp_path)]) == 1

    assert asked == list(fred["code"])
    checked = pd.read_csv(tmp_path / "series_checked.csv", keep_default_na=False)
    assert list(checked["code"]) == list(fred["code"])
    failing = checked.iloc[1]
    assert failing["result"] == f"FRED metadata for {wrong}: HTTP 400: The series does not exist."
    assert [failing[field] for field in cli.METADATA_FIELDS] == ["", "", "", ""]
    assert list(checked["result"] == "ok") == [code != wrong for code in fred["code"]]
    out, err = capsys.readouterr()
    assert "The series does not exist" in out
    assert err == ""
    assert FAKE_KEY not in out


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
    monkeypatch.setattr(cli, "fetch_all", lambda *args: pytest.fail("fetch ran after a rejected key"))

    assert main([command, "--data", str(repo / "data"), "--results", str(repo / "out")]) == 2

    out, err = capsys.readouterr()
    assert "Traceback" not in err
    assert len(err.splitlines()) == 1
    assert "FRED_API_KEY" in err and "rejected" in err
    assert out == ""
    assert FAKE_KEY not in out + err
    assert len(calls) == 1  # the first rejection ends the command
    assert not (repo / "out").exists()
