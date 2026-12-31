import subprocess
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests
from eu_synthetic import REGISTRY_COLUMNS, make_cache, make_forecasts, make_registry

from tail_scorecard import apps, cli, sources
from tail_scorecard.cli import main
from tail_scorecard.eu_growth import commands, report
from tail_scorecard.eu_growth import scoring as eu_scoring
from tail_scorecard.eu_growth.backtest import FORECAST_COLUMNS
from tail_scorecard.eu_growth.scoring import LABELLED, SCORECARD_COLUMNS, TEST_SIZE_COLUMNS
from tail_scorecard.eu_growth.verdict import LABELS
from tail_scorecard.guard import UsageError
from tail_scorecard.registry import load_registry
from tail_scorecard.sources import SEARCH_COLUMNS, SourceError
from tail_scorecard.us_costs import commands as us_commands

APP = ["--app", "eu-growth"]
RULES = "docs/READING-RULES-eu-growth.md"
FIRST_RULES = "docs/READING-RULES.md"
README = (
    "# Title\n\n<!-- result:start -->\nthe first application's result\n<!-- result:end -->\n\n"
    "## Second\n\n<!-- eu-growth:start -->\n<!-- eu-growth:end -->\n\nAfter.\n"
)
FAKE_KEY = "not-a-real-key-0123456789"
CODES = ["AT", "BE", "DE", "ES", "FI", "FR", "IT", "NL", "PT", "SE", "IE", "LU"]  # the last two are `extra`
STRESS_KEY = "CLIFS.M.{country}._Z.4F.EC.CLIFS_CI.IDX"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
CHARTS = ["credit_measures.png", "skill.png", "forecast_vs_outcome.png"]
SCORE_FILES = ["scorecard.csv", "test_size.csv", "by_country.csv", "scorecard_all_countries.csv"]
SHARES = ["share_gdp_vintage", "share_credit_vintage", "share_vintage"]


def coded(name: str) -> str:
    """A key or a country of the synthetic panel, with the country's code in place of its number."""
    return name[:-3] + CODES[int(name[-2:]) - 1].lower() if "_" in name else CODES[int(name[-2:]) - 1]


def panel_registry(countries: int = 12) -> pd.DataFrame:
    """The synthetic registry with real country codes: GDP and credit from FRED, stress from the ECB."""
    reg = make_registry(countries)
    reg["key"] = reg["key"].map(coded)
    reg["country"] = reg["country"].map(coded)
    stress = reg["role"] == "stress"
    reg["source"] = np.where(stress, "ecb", "fred")
    reg["code"] = np.where(stress, reg["country"].map(lambda c: STRESS_KEY.format(country=c)), reg["key"].str.upper())
    reg["pub_lag_months"] = reg["pub_lag_months"].astype(int)
    return reg


def panel_cache(**kwargs) -> dict[str, pd.DataFrame]:
    return {coded(key): frame for key, frame in make_cache(**kwargs).items()}


def with_modes(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Synthetic forecasts with the modes the backtest records: GDP from vintages from 2010, credit from 2015."""
    out = forecasts.copy()
    out["gdp_mode"] = np.where(out["origin"] >= "2010-01-01", "vintage", "lagged")
    out["credit_mode"] = np.where(out["origin"] >= "2015-01-01", "vintage", "lagged")
    return out


def git(repo, *args):
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", *identity, *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """No test reaches a source: one that expects a request puts its own fake in the commands' module."""
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: pytest.fail("the network was used"))


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A git repository with both rules files written, only the first application's committed."""
    root = tmp_path / "repo"
    (root / "docs").mkdir(parents=True)
    (root / RULES).write_text("# Reading rules of the second application\n", encoding="utf-8")
    (root / FIRST_RULES).write_text("# Reading rules\n", encoding="utf-8")
    (root / "README.md").write_text(README, encoding="utf-8")
    git(root, "init", "-q")
    git(root, "add", FIRST_RULES)
    git(root, "commit", "-q", "-m", "the first application's rules")
    monkeypatch.chdir(root)
    return root


def commit_rules(repo):
    git(repo, "add", RULES)
    git(repo, "commit", "-q", "-m", "reading rules")


@pytest.fixture
def registry(monkeypatch):
    """The synthetic registry in place of the packaged one."""
    reg = panel_registry()
    monkeypatch.setattr(commands, "load_registry", lambda name: reg.copy())
    return reg


def use_registry(monkeypatch, reg):
    monkeypatch.setattr(commands, "load_registry", lambda name: reg.copy())


def one_error_line(capsys):
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert len(err.splitlines()) == 1
    return err


def files_under(directory: Path) -> set[str]:
    return {str(path.relative_to(directory)) for path in directory.rglob("*") if path.is_file()}


# the application


def test_eu_growth_is_the_second_application():
    application = apps.APPLICATIONS["eu-growth"]

    assert list(apps.APPLICATIONS) == ["us-costs", "eu-growth"]
    assert application.name == "eu-growth" and application.rules == RULES
    assert application.data == Path("data/eu_growth") and application.results == Path("results/eu_growth")
    assert list(application.commands) == [
        "find-series",
        "check-series",
        "fetch",
        "backtest",
        "score",
        "report",
        "credit-comovement",
    ]
    assert set(application.help) == set(application.commands)
    assert application.all_steps == ("check-series", "fetch", "backtest", "score", "report")
    assert application.options == {}


def test_the_directories_default_to_those_of_the_application():
    args = cli._parser(apps.APPLICATIONS["eu-growth"]).parse_args([*APP, "score"])
    assert args.data == Path("data/eu_growth") and args.results == Path("results/eu_growth")


def test_backtest_takes_no_targets_here(capsys):
    with pytest.raises(SystemExit) as stopped:
        main([*APP, "backtest", "--targets", "gdp_at"])
    assert stopped.value.code == 2
    assert "--targets" in capsys.readouterr().err


def test_all_runs_the_five_steps_in_order_after_the_guard(repo, monkeypatch, capsys):
    ran = []
    for name in list(commands.COMMANDS):
        monkeypatch.setitem(commands.COMMANDS, name, lambda args, name=name: ran.append(name) or 0)

    assert main([*APP, "all"]) == 2
    assert RULES in one_error_line(capsys) and ran == []

    commit_rules(repo)
    assert main([*APP, "all"]) == 0
    assert ran == ["check-series", "fetch", "backtest", "score", "report"]


# the guard


@pytest.mark.parametrize("state", ["untracked", "staged", "modified", "deleted"])
def test_backtest_refuses_without_committed_reading_rules(repo, registry, capsys, state):
    if state == "staged":
        git(repo, "add", RULES)
    if state in ("modified", "deleted"):
        commit_rules(repo)
    if state == "modified":
        (repo / RULES).write_text("# Reading rules\n\nA later change of mind.\n", encoding="utf-8")
    if state == "deleted":
        (repo / RULES).unlink()

    assert main([*APP, "backtest"]) == 2

    assert RULES in one_error_line(capsys)  # the first application's rules are committed, and do not count
    assert not (repo / "data").exists() and not (repo / "results").exists()


# the registry


def test_the_packaged_registry_names_four_series_for_each_of_its_countries():
    assert commands.REGISTRY_COLUMNS == REGISTRY_COLUMNS
    reg = commands.read_registry()

    assert set(REGISTRY_COLUMNS) <= set(reg.columns)
    assert len(reg) == 72 and reg["country"].nunique() == 18
    assert (reg.groupby("country")["role"].apply(sorted).map(tuple) == ("bank", "gdp", "stress", "total")).all()
    assert set(reg.loc[reg["panel"] == "extra", "country"]) == {"IE", "LU"}
    assert reg.loc[reg["panel"] == "main", "country"].nunique() == 16
    by_role = reg.groupby("role")["source"].agg(lambda sources: tuple(sorted(set(sources))))
    assert by_role.to_dict() == {"bank": ("fred",), "gdp": ("oecd",), "stress": ("ecb",), "total": ("fred",)}
    assert reg.groupby("role")["pub_lag_months"].agg(lambda lags: tuple(set(lags))).to_dict() == {
        "bank": (6,),
        "gdp": (3,),
        "stress": (1,),
        "total": (6,),
    }


@pytest.mark.parametrize("command", ["check-series", "fetch", "backtest", "all"])
def test_a_command_that_needs_series_says_that_the_registry_has_none(repo, monkeypatch, capsys, command):
    commit_rules(repo)
    monkeypatch.setenv("FRED_API_KEY", FAKE_KEY)
    use_registry(monkeypatch, panel_registry().iloc[:0])

    assert main([*APP, command]) == 2

    err = one_error_line(capsys)
    assert "registry_eu_growth.csv" in err and "find-series" in err
    assert not (repo / "data").exists() and not (repo / "results").exists()


@pytest.mark.parametrize(("command", "before"), [("score", "backtest"), ("report", "backtest")])
def test_score_and_report_without_forecasts_name_the_step_before(repo, capsys, command, before):
    assert main([*APP, command]) == 2
    assert before in one_error_line(capsys)
    assert not (repo / "results").exists()


@pytest.mark.parametrize(
    ("change", "named"),
    [
        ({"country": "IE", "panel": "main"}, "IE"),
        ({"country": "LU", "panel": "main"}, "LU"),
        ({"country": "ie", "panel": "main"}, "ie"),
        ({"country": "Ireland", "panel": "extra"}, "Ireland"),  # a country is named by its code
        ({"country": "US", "panel": "main"}, "US"),
        ({"panel": "Main"}, "Main"),
        ({"key": "../unrate"}, "../unrate"),
        ({"key": "sub/gdp"}, "sub/gdp"),
        ({"key": ""}, "key"),
        ({"role": "target"}, "target"),
    ],
)
def test_a_registry_row_that_breaks_a_rule_of_the_application_is_refused(monkeypatch, change, named):
    reg = panel_registry(2)
    for column, value in change.items():
        reg.loc[0, column] = value
    use_registry(monkeypatch, reg)

    with pytest.raises(UsageError) as refused:
        commands.read_registry()

    assert named in str(refused.value) and "\n" not in str(refused.value)


@pytest.mark.parametrize("key", ["forecasts", "forecasts_all"])
def test_a_registry_key_may_not_name_a_file_of_the_backtest(monkeypatch, key):
    reg = panel_registry(2)
    reg.loc[0, "key"] = key
    use_registry(monkeypatch, reg)

    with pytest.raises(UsageError) as refused:
        commands.read_registry()

    assert repr(key) in str(refused.value) and "\n" not in str(refused.value)


@pytest.mark.parametrize(
    ("columns", "named"),
    [(["key"], "a second row with this key"), (["country", "role"], "a second gdp series for AT")],
)
def test_a_registry_with_two_rows_for_one_thing_is_refused(repo, monkeypatch, capsys, columns, named):
    reg = panel_registry(2)
    again = reg.iloc[[0]].copy()
    if "key" not in columns:
        again["key"] = "another_key"
    else:
        again["country"] = "FR"  # the same key, for another country
    use_registry(monkeypatch, pd.concat([reg, again], ignore_index=True))
    commit_rules(repo)
    monkeypatch.setattr(commands, "fetch_all", lambda *args: pytest.fail("fetch ran"))

    assert main([*APP, "fetch"]) == 2

    assert named in one_error_line(capsys)


def test_ireland_and_luxembourg_are_allowed_outside_the_main_panel(registry):
    reg = commands.read_registry()
    assert set(reg.loc[reg["country"].isin(["IE", "LU"]), "panel"]) == {"extra"}
    pd.testing.assert_frame_equal(reg, registry)


def test_a_registry_without_a_column_of_the_application_is_refused(monkeypatch):
    use_registry(monkeypatch, panel_registry(2).drop(columns="panel"))
    with pytest.raises(UsageError, match="panel"):
        commands.read_registry()


def test_a_broken_registry_stops_a_command_with_one_line(repo, monkeypatch, capsys):
    commit_rules(repo)
    reg = panel_registry()
    reg.loc[reg["country"] == "IE", "panel"] = "main"
    use_registry(monkeypatch, reg)
    monkeypatch.setattr(commands, "fetch_all", lambda *args: pytest.fail("fetch ran"))

    for command in ("check-series", "fetch", "backtest"):
        assert main([*APP, command]) == 2
        assert "IE" in one_error_line(capsys)


# find-series


def fake_search(found: dict[str, list[dict]]):
    """A search that returns the rows of `found` for a search text, and none for any other."""
    asked = []

    def search(text, limit=20):
        asked.append((text, limit))
        return pd.DataFrame(found.get(text, []), columns=SEARCH_COLUMNS)

    return search, asked


def candidate(code, title, units="Percentage of GDP", adjustment="Not Seasonally Adjusted"):
    return {
        "id": code,
        "title": title,
        "units": units,
        "frequency": "Quarterly",
        "seasonal_adjustment": adjustment,
        "observation_start": "1970-01-01",
        "observation_end": "2026-04-01",
        "last_updated": "2026-12-01 10:00:00-06",
    }


def monthly(first="1999-01-01", months=24, fetched="2026-12-30"):
    return pd.DataFrame(
        {
            "obs_date": pd.date_range(first, periods=months, freq="MS"),
            "value": 0.1,
            "realtime_start": pd.Timestamp(fetched),
            "realtime_end": sources.OPEN_END,
        }
    )[sources.COLUMNS]


def test_the_countries_searched_are_the_member_states_and_the_united_kingdom():
    assert len(commands.COUNTRIES) == 28 and "GB" in commands.COUNTRIES
    assert all(len(code) == 2 and code.isupper() for code in commands.COUNTRIES)
    assert commands.COUNTRIES["DE"] == "Germany" and commands.COUNTRIES["GB"] == "United Kingdom"
    assert commands.EXCLUDED == ("IE", "LU") and set(commands.EXCLUDED) <= set(commands.COUNTRIES)
    assert set(commands.SEARCH_TEXTS) == {"gdp", "total", "bank"}
    assert all("{country}" in text for text in commands.SEARCH_TEXTS.values())


def test_find_series_writes_the_candidates_and_leaves_the_registry_alone(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FRED_API_KEY", FAKE_KEY)
    packaged = files("tail_scorecard").joinpath("data/registry_eu_growth.csv")
    before = packaged.read_bytes()
    gdp_text = commands.SEARCH_TEXTS["gdp"].format(country="Germany")
    bank_text = commands.SEARCH_TEXTS["bank"].format(country="Germany")
    found = {
        gdp_text: [
            candidate("FAKEGDP1", "A real GDP of Germany", "Millions of Chained Euros", "Seasonally Adjusted"),
            candidate("FAKEGDP2", "Another real GDP of Germany", "Index", "Not Seasonally Adjusted"),
        ],
        bank_text: [candidate("FAKEBANK", "Bank credit of Germany")],
    }
    search, asked = fake_search(found)
    monkeypatch.setattr(commands, "fred_search", search)
    keys = []

    def ecb(key):
        keys.append(key)
        if ".FR." in key:
            raise SourceError(f"ECB series {key}: HTTP 404")
        return monthly("1999-01-01", 24)

    monkeypatch.setattr(commands, "ecb_series", ecb)

    assert main([*APP, "find-series"]) == 0

    assert packaged.read_bytes() == before
    assert files_under(tmp_path) == {"results/eu_growth/series_candidates.csv"}
    table = pd.read_csv("results/eu_growth/series_candidates.csv", dtype=str, keep_default_na=False)
    assert list(table.columns) == commands.CANDIDATE_COLUMNS
    assert commands.CANDIDATE_COLUMNS == [
        "country",
        "role",
        "source",
        "code",
        "title",
        "units",
        "frequency",
        "seasonal_adjustment",
        "observation_start",
        "observation_end",
        "last_updated",
        "result",
    ]
    # every country is asked for each of the three roles, by name, and for its stress key
    assert sorted(text for text, _ in asked) == sorted(
        text.format(country=name) for text in commands.SEARCH_TEXTS.values() for name in commands.COUNTRIES.values()
    )
    assert {limit for _, limit in asked} == {commands.SEARCH_LIMIT}
    assert sorted(keys) == sorted(STRESS_KEY.format(country=code) for code in commands.COUNTRIES)

    germany = table[table["country"] == "DE"]
    gdp = germany[germany["role"] == "gdp"]
    assert list(gdp["code"]) == ["FAKEGDP1", "FAKEGDP2"]  # best match first, as the search gives them
    first = gdp.iloc[0]
    assert (first["source"], first["title"], first["units"]) == (
        "fred",
        "A real GDP of Germany",
        "Millions of Chained Euros",
    )
    assert (first["frequency"], first["seasonal_adjustment"]) == ("Quarterly", "Seasonally Adjusted")
    assert (first["observation_start"], first["observation_end"]) == ("1970-01-01", "2026-04-01")
    assert first["result"] == "candidate"
    total = germany[germany["role"] == "total"]
    assert len(total) == 1 and total.iloc[0]["code"] == "" and total.iloc[0]["result"] == "none found"
    stress = germany[germany["role"] == "stress"].iloc[0]
    assert (stress["source"], stress["code"]) == ("ecb", STRESS_KEY.format(country="DE"))
    assert (stress["observation_start"], stress["observation_end"]) == ("1999-01", "2000-12")
    assert (stress["frequency"], stress["result"]) == ("Monthly", "exists")
    france = table[(table["country"] == "FR") & (table["role"] == "stress")].iloc[0]
    assert "HTTP 404" in france["result"] and france["observation_end"] == ""
    assert len(table) == 28 * 4 + 1  # one row per country and role, and Germany's second GDP candidate

    out, err = capsys.readouterr()
    assert err == ""
    assert "FAKEGDP2" in out and "none found" in out and FAKE_KEY not in out
    assert "series_candidates.csv" in out.splitlines()[-1]


def test_find_series_without_a_key_exits_2_with_one_line(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.setattr(commands, "ecb_series", lambda key: pytest.fail("the ECB was asked"))

    assert main([*APP, "find-series"]) == 2

    assert "FRED_API_KEY" in one_error_line(capsys)
    assert files_under(tmp_path) == set()


def test_find_series_lists_a_search_that_fails_and_goes_on(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FRED_API_KEY", FAKE_KEY)

    def search(text, limit=20):
        if "Austria" in text:
            raise SourceError(f"FRED search for {text!r}: HTTP 500")
        return pd.DataFrame(columns=SEARCH_COLUMNS)

    monkeypatch.setattr(commands, "fred_search", search)
    monkeypatch.setattr(commands, "ecb_series", lambda key: monthly())

    assert main([*APP, "find-series"]) == 0

    table = pd.read_csv("results/eu_growth/series_candidates.csv", dtype=str, keep_default_na=False)
    austria = table[(table["country"] == "AT") & (table["source"] == "fred")]
    assert len(austria) == 3 and all("HTTP 500" in result for result in austria["result"])
    assert set(table.loc[(table["country"] == "BE") & (table["source"] == "fred"), "result"]) == {"none found"}


def test_find_series_stops_at_a_rejected_key(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FRED_API_KEY", FAKE_KEY)

    def search(text, limit=20):
        raise sources.KeyRejected("FRED search: the key in FRED_API_KEY was rejected (HTTP 400)")

    monkeypatch.setattr(commands, "fred_search", search)
    monkeypatch.setattr(commands, "ecb_series", lambda key: monthly())

    assert main([*APP, "find-series"]) == 2

    assert "rejected" in one_error_line(capsys)
    assert files_under(tmp_path) == set()


# check-series


def good_metadata(row) -> dict:
    return {
        "title": f"The series {row['code']}",
        "units": "Percentage of GDP",
        "frequency": "Quarterly",
        "seasonal_adjustment": "Seasonally Adjusted",
        "observation_start": "1980-01-01",
        "observation_end": f"{pd.Timestamp.today() - pd.DateOffset(months=5):%Y-%m-%d}",
    }


def checking_registry(countries=2) -> pd.DataFrame:
    """A registry whose rows use every further column of the check."""
    reg = panel_registry(countries)
    reg["max_age_months"] = "12"
    gdp = reg["role"] == "gdp"
    reg.loc[gdp, "seasonal_adjustment_must_contain"] = "Seasonally Adjusted"
    reg.loc[reg["role"].isin(["bank", "total"]), "units_must_contain"] = "Percentage of GDP"
    return reg


def recent_months(months=36, ending_months_ago=2):
    last = (pd.Timestamp.today().to_period("M") - ending_months_ago).to_timestamp()
    return monthly(f"{last - pd.DateOffset(months=months - 1):%Y-%m-%d}", months)


def test_check_series_checks_fred_rows_by_their_metadata_and_ecb_rows_by_their_data(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FRED_API_KEY", FAKE_KEY)
    reg = checking_registry()
    use_registry(monkeypatch, reg)
    by_code = {row["code"]: row for row in reg.to_dict("records")}
    monkeypatch.setattr(commands, "fred_metadata", lambda code: good_metadata(by_code[code]))
    asked = []
    monkeypatch.setattr(commands, "ecb_series", lambda key: asked.append(key) or recent_months())

    assert main([*APP, "check-series"]) == 0

    table = pd.read_csv("results/eu_growth/series_checked.csv", dtype=str, keep_default_na=False)
    assert list(table.columns) == commands.CHECKED_COLUMNS
    assert list(table["key"]) == list(reg["key"]) and set(table["result"]) == {"ok"}
    assert asked == [STRESS_KEY.format(country=code) for code in ("AT", "BE")]
    stress = table[table["role"] == "stress"].iloc[0]
    assert stress["frequency"] == "Monthly" and stress["title"] == ""
    assert stress["observation_end"] == f"{pd.Timestamp.today().to_period('M') - 2}"
    gdp = table[table["key"] == "gdp_at"].iloc[0]
    assert (gdp["country"], gdp["code"], gdp["units"]) == ("AT", "GDP_AT", "Percentage of GDP")
    assert files_under(tmp_path) == {"results/eu_growth/series_checked.csv"}
    out, err = capsys.readouterr()
    assert err == "" and len(out.splitlines()) == len(reg) and FAKE_KEY not in out


def test_check_series_exits_1_and_names_each_problem_in_its_row(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FRED_API_KEY", FAKE_KEY)
    reg = checking_registry()
    use_registry(monkeypatch, reg)
    by_code = {row["code"]: row for row in reg.to_dict("records")}

    def metadata(code):
        made = good_metadata(by_code[code])
        if code == "GDP_AT":
            made["seasonal_adjustment"] = "Not Seasonally Adjusted"
        if code == "BANK_AT":
            made["observation_end"] = "2023-10-01"  # a copy that stopped
        if code == "TOTAL_AT":
            made["units"] = "Billions of Euros"
        if code == "GDP_BE":
            raise SourceError("FRED metadata for GDP_BE: HTTP 400: The series does not exist.")
        return made

    def ecb(key):
        if ".AT." in key:
            return recent_months(ending_months_ago=31)  # stale
        frame = recent_months(months=12)
        return frame.assign(obs_date=pd.date_range(end=frame["obs_date"].max(), periods=12, freq="QS"))  # quarterly

    monkeypatch.setattr(commands, "fred_metadata", metadata)
    monkeypatch.setattr(commands, "ecb_series", ecb)

    assert main([*APP, "check-series"]) == 1

    result = pd.read_csv("results/eu_growth/series_checked.csv", dtype=str, keep_default_na=False).set_index("key")[
        "result"
    ]
    assert "begins with 'Not'" in result["gdp_at"]
    assert "2023-10-01" in result["bank_at"]
    assert "'Billions of Euros'" in result["total_at"]
    assert "does not exist" in result["gdp_be"]
    assert "more than 12 months" in result["stress_at"]
    assert "frequency 'Quarterly', expected 'Monthly'" in result["stress_be"]
    assert result["bank_be"] == "ok" and result["total_be"] == "ok"
    assert capsys.readouterr().err == ""


def test_check_series_lists_an_ecb_series_that_does_not_exist(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FRED_API_KEY", FAKE_KEY)
    reg = checking_registry(1)
    use_registry(monkeypatch, reg)
    by_code = {row["code"]: row for row in reg.to_dict("records")}
    monkeypatch.setattr(commands, "fred_metadata", lambda code: good_metadata(by_code[code]))

    def ecb(key):
        raise SourceError(f"ECB series {key}: HTTP 404")

    monkeypatch.setattr(commands, "ecb_series", ecb)

    assert main([*APP, "check-series"]) == 1

    table = pd.read_csv("results/eu_growth/series_checked.csv", dtype=str, keep_default_na=False)
    assert "HTTP 404" in table.set_index("key")["result"]["stress_at"]


def test_check_series_checks_an_oecd_row_by_the_description_of_one_download(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FRED_API_KEY", raising=False)  # no row is from FRED, so no key is needed
    reg = checking_registry(5)
    reg = reg[reg["role"] == "gdp"].reset_index(drop=True)
    reg["source"] = "oecd"
    reg["title_must_contain"] = ["Austria", "Belgium", "Germany", "Spain", "Finland"]
    reg["units_must_contain"] = "PPP converted;Chain linked volume"
    use_registry(monkeypatch, reg)
    recent = f"{pd.Timestamp.today() - pd.DateOffset(months=5):%Y-%m}"
    asked = []

    def described(code):
        asked.append(code)
        if code == "GDP_FI":
            raise SourceError("OECD series GDP_FI: PRICE_BASE is 'V', not 'LR'")
        return {
            "title": "Gross domestic product, "
            + {"GDP_BE": "Bulgaria", "GDP_DE": "Germany"}.get(code, "Austria, Spain"),
            "units": "US dollars, PPP converted, " + ("Current prices" if code == "GDP_BE" else "Chain linked volume"),
            "frequency": "Quarterly",
            "seasonal_adjustment": "Calendar and seasonally adjusted",
            "observation_start": "1980-01",
            "observation_end": "2023-10" if code == "GDP_DE" else recent,
        }

    monkeypatch.setattr(commands, "oecd_description", described)

    assert main([*APP, "check-series"]) == 1

    assert asked == list(reg["code"])  # one download for each series
    table = pd.read_csv("results/eu_growth/series_checked.csv", dtype=str, keep_default_na=False).set_index("key")
    assert table["result"]["gdp_at"] == "ok" and table["result"]["gdp_es"] == "ok"
    assert table["title"]["gdp_at"] == "Gross domestic product, Austria, Spain"
    assert table["observation_end"]["gdp_at"] == recent
    assert "lacks 'Belgium'" in table["result"]["gdp_be"] and "Current prices" in table["result"]["gdp_be"]
    assert "'2023-10', more than 12 months" in table["result"]["gdp_de"]
    assert table["result"]["gdp_fi"] == "OECD series GDP_FI: PRICE_BASE is 'V', not 'LR'"
    assert capsys.readouterr().err == ""


def test_check_series_without_a_key_exits_2_with_one_line(tmp_path, monkeypatch, registry, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.setattr(commands, "ecb_series", lambda key: pytest.fail("the ECB was asked"))

    assert main([*APP, "check-series"]) == 2

    assert "FRED_API_KEY" in one_error_line(capsys)
    assert files_under(tmp_path) == set()


def test_check_series_stops_at_a_rejected_key_and_writes_nothing(tmp_path, monkeypatch, registry, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FRED_API_KEY", FAKE_KEY)

    def rejected(code):
        raise sources.KeyRejected("FRED metadata: the key in FRED_API_KEY was rejected (HTTP 400)")

    monkeypatch.setattr(commands, "fred_metadata", rejected)

    assert main([*APP, "check-series"]) == 2

    assert "rejected" in one_error_line(capsys)
    assert files_under(tmp_path) == set()


# fetch


@pytest.fixture
def first_application_cache(repo):
    """The cache and a result of the first application in the working directory, and what those files hold."""
    (repo / "data").mkdir()
    (repo / "results").mkdir()
    held = {}
    for name in ("unrate", "oil", "forecasts"):
        path = repo / "data" / f"{name}.parquet"
        monthly(months=6).assign(value=float(len(name))).to_parquet(path, index=False)
        held[path] = path.read_bytes()
    published = repo / "results" / "scorecard.csv"
    published.write_text("published\n", encoding="utf-8")
    held[published] = published.read_bytes()
    return held


def unchanged(held) -> bool:
    return all(path.read_bytes() == content for path, content in held.items())


def test_fetch_writes_only_under_the_cache_of_this_application(first_application_cache, monkeypatch, registry, capsys):
    monkeypatch.setenv("FRED_API_KEY", FAKE_KEY)
    monkeypatch.setattr(sources, "fred_vintages", lambda code, get=None, sleep=None: monthly(months=8))
    monkeypatch.setattr(sources, "ecb_series", lambda code, get=None, sleep=None: monthly(months=9))

    assert main([*APP, "fetch"]) == 0

    assert unchanged(first_application_cache)
    first = {"unrate.parquet", "oil.parquet", "forecasts.parquet"}
    assert files_under(Path("data")) == first | {f"eu_growth/{key}.parquet" for key in registry["key"]}
    assert files_under(Path("results")) == {"scorecard.csv"}
    assert len(pd.read_parquet("data/eu_growth/stress_at.parquet")) == 9
    out, err = capsys.readouterr()
    assert err == "" and out.splitlines() == [f"{key}: ok" for key in registry["key"]]


@pytest.mark.parametrize(
    "command", ["fetch", "backtest", "find-series", "check-series", "score", "report", "credit-comovement"]
)
@pytest.mark.parametrize(
    "where",
    [["--data", "data"], ["--data", "./data/"], ["--results", "results"], ["--data", "results"], ["--results", "data"]],
)
def test_no_command_takes_a_directory_of_the_first_application(
    first_application_cache, repo, monkeypatch, registry, capsys, command, where
):
    commit_rules(repo)
    monkeypatch.setenv("FRED_API_KEY", FAKE_KEY)
    for name in ("fetch_all", "fred_search", "fred_metadata", "ecb_series"):
        monkeypatch.setattr(commands, name, lambda *args, **kwargs: pytest.fail("a source was asked"))
    before = files_under(repo / "data") | files_under(repo / "results")

    assert main([*APP, command, *where]) == 2

    assert "us-costs" in one_error_line(capsys)
    assert unchanged(first_application_cache)
    assert files_under(repo / "data") | files_under(repo / "results") == before


@pytest.mark.parametrize(("option", "name"), [("--data", "data"), ("--results", "results")])
def test_another_spelling_of_a_directory_of_the_first_application_is_refused(
    first_application_cache, repo, monkeypatch, registry, capsys, option, name
):
    spelling = name.upper()
    if not (repo / spelling).exists():  # a case-sensitive filesystem: another name for the directory is a link
        (repo / spelling).symlink_to(name, target_is_directory=True)
    monkeypatch.setenv("FRED_API_KEY", FAKE_KEY)
    monkeypatch.setattr(commands, "fetch_all", lambda *args: pytest.fail("fetch ran"))

    assert main([*APP, "fetch", option, spelling]) == 2

    assert "us-costs" in one_error_line(capsys)
    assert unchanged(first_application_cache)


def test_fetch_exits_2_when_a_series_fails_and_names_the_first_problem(tmp_path, monkeypatch, registry, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FRED_API_KEY", FAKE_KEY)
    statuses = {"gdp_at": "ok", "bank_at": "FRED observations for X: HTTP 500", "stress_at": "ok"}
    seen = {}

    def fake_fetch_all(reg, cache_dir):
        seen["keys"], seen["cache_dir"] = list(reg["key"]), cache_dir
        return statuses

    monkeypatch.setattr(commands, "fetch_all", fake_fetch_all)

    assert main([*APP, "fetch"]) == 2

    out, err = capsys.readouterr()
    assert seen == {"keys": list(registry["key"]), "cache_dir": Path("data/eu_growth")}
    assert len(out.splitlines()) == 3 and len(err.splitlines()) == 1
    assert "1 of 3" in err and "HTTP 500" in err and FAKE_KEY not in out + err


def test_fetch_without_a_key_exits_2_with_one_line(tmp_path, monkeypatch, registry, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FRED_API_KEY", raising=False)

    assert main([*APP, "fetch"]) == 2

    assert "FRED_API_KEY" in one_error_line(capsys)
    assert files_under(tmp_path) == set()


# backtest, score and report


def test_backtest_needs_a_cache(repo, registry, capsys):
    commit_rules(repo)

    assert main([*APP, "backtest"]) == 2

    assert "fetch" in one_error_line(capsys)
    assert not (repo / "results").exists()


@pytest.fixture(scope="module")
def synthetic_cache():
    return panel_cache(quarters=81)


def test_the_commands_run_end_to_end_on_a_synthetic_cache(repo, registry, synthetic_cache, monkeypatch, capsys):
    commit_rules(repo)
    data = repo / "data" / "eu_growth"
    data.mkdir(parents=True)
    for key, frame in synthetic_cache.items():
        if not key.endswith("_lu"):  # one country was not fetched
            frame.to_parquet(data / f"{key}.parquet", index=False)
    cached = files_under(repo / "data")

    assert main([*APP, "backtest"]) == 0

    assert files_under(repo / "data") == cached | {"eu_growth/forecasts.parquet", "eu_growth/forecasts_all.parquet"}
    main_panel = pd.read_parquet(data / "forecasts.parquet")
    everyone = pd.read_parquet(data / "forecasts_all.parquet")
    assert list(main_panel.columns) == [*FORECAST_COLUMNS, "outcome"] == list(everyone.columns)
    assert set(main_panel["country"]) == set(CODES[:10])
    assert set(everyone["country"]) == set(CODES) - {"LU"}
    assert set(main_panel["horizon"]) == {4, 12} and main_panel["outcome"].notna().any()
    notes = pd.read_csv(repo / "results" / "eu_growth" / "notes.csv")
    assert list(notes.columns) == ["country", "note"] and list(notes["country"]) == ["LU"]
    out, err = capsys.readouterr()
    assert err == "" and "LU: dropped" in out

    assert main([*APP, "score"]) == 0

    results = repo / "results" / "eu_growth"
    assert files_under(results) == {"notes.csv", *SCORE_FILES}
    card = pd.read_csv(results / "scorecard.csv")
    assert card["label"].notna().sum() == 6
    assert pd.read_csv(results / "scorecard_all_countries.csv")["label"].isna().all()
    assert len(pd.read_csv(results / "test_size.csv")) == 6

    assert main([*APP, "report"]) == 0

    assert files_under(results) == {"notes.csv", *SCORE_FILES, *CHARTS}  # a picture of the credit measures, no table
    for name in CHARTS:
        content = (results / name).read_bytes()
        assert content.startswith(PNG_SIGNATURE) and len(content) > 5000
    readme = (repo / "README.md").read_text(encoding="utf-8")
    start, end = readme.index("<!-- eu-growth:start -->"), readme.index("<!-- eu-growth:end -->")
    assert readme[:start] == README[: README.index("<!-- eu-growth:start -->")]  # the first result is as it was
    assert readme[end:] == "<!-- eu-growth:end -->\n\nAfter.\n"
    block = readme[start:end]
    assert block.count("| `bank_credit` | `stress` |") == 4  # two tables, two horizons
    assert not any(f"{code} " in block or f"`{code}`" in block for code in CODES)
    assert capsys.readouterr().err == ""
    assert files_under(repo / "data") == cached | {"eu_growth/forecasts.parquet", "eu_growth/forecasts_all.parquet"}


@pytest.fixture(scope="module")
def forecasts():
    return with_modes(make_forecasts(countries=8, origins=64))


@pytest.fixture
def scored(tmp_path, monkeypatch, forecasts):
    """A working directory with the forecasts of both panels in the cache; the size is not simulated."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(eu_scoring, "simulate_size", lambda n_origins, horizon, n_countries: (0.2, -1.5))
    data = tmp_path / "data" / "eu_growth"
    data.mkdir(parents=True)
    forecasts[forecasts["country"] != "c08"].to_parquet(data / "forecasts.parquet", index=False)
    forecasts.to_parquet(data / "forecasts_all.parquet", index=False)
    return tmp_path


def test_score_writes_four_files_and_exactly_six_labels(scored, capsys):
    assert main([*APP, "score"]) == 0

    results = scored / "results" / "eu_growth"
    assert files_under(results) == set(SCORE_FILES)
    card = pd.read_csv(results / "scorecard.csv")
    assert list(card.columns) == [*SCORECARD_COLUMNS[:-1], *SHARES, "label"]
    labelled = card[card["label"].notna()]
    assert len(labelled) == 6 and set(labelled["label"]) <= set(LABELS)
    assert set(zip(labelled["horizon"], labelled["model"], labelled["benchmark"], strict=True)) == {
        (horizon, model, benchmark) for horizon in (4, 12) for model, benchmark in LABELLED
    }
    assert set(labelled["quantile"]) == {0.10} and set(labelled["sample"]) == {"full"}
    assert set(labelled["n_countries"]) == {7.0}

    size = pd.read_csv(results / "test_size.csv")
    assert list(size.columns) == TEST_SIZE_COLUMNS and len(size) == 6
    assert set(size["rule"]) == {"statistic < critical_value"} and set(size["n_countries"]) == {7}
    assert set(size["n_origins"]) == {64}

    everyone = pd.read_csv(results / "scorecard_all_countries.csv")
    assert list(everyone.columns) == list(card.columns) and len(everyone) == len(card)
    assert everyone["label"].isna().all()  # numbers only
    assert set(everyone["n_countries"]) == {8.0}
    assert (results / "scorecard_all_countries.csv").read_text(encoding="utf-8").count("beat") == 0

    by_country = pd.read_csv(results / "by_country.csv")
    assert list(by_country.columns) == eu_scoring.BY_COUNTRY_COLUMNS
    assert "forecast" not in by_country.columns and "c08" not in set(by_country["country"])
    out, err = capsys.readouterr()
    assert err == "" and "6 labelled" in out


def test_the_scorecard_gives_the_share_of_scored_forecasts_read_from_vintages(scored):
    assert main([*APP, "score"]) == 0

    card = pd.read_csv(scored / "results" / "eu_growth" / "scorecard.csv")
    row = card[(card["horizon"] == 4) & (card["sample"] == "full")].iloc[0]
    # 64 origins from 2000Q1: GDP is read from vintages at the 24 from 2010Q1, credit at the 4 from 2015Q1
    assert row["share_gdp_vintage"] == pytest.approx(24 / 64)
    assert row["share_credit_vintage"] == pytest.approx(4 / 64)
    assert row["share_vintage"] == pytest.approx(4 / 64)
    assert card[SHARES].notna().all().all()


@pytest.mark.parametrize(
    ("lacking", "named"),
    [
        (lambda f: f[f["horizon"] != 12], "12 quarters"),
        (lambda f: f[~((f["horizon"] == 4) & (f["model"] == "total_credit"))], "`total_credit`"),
        (lambda f: f[~((f["horizon"] == 12) & (f["model"] == "stress"))], "`stress`"),
        (lambda f: f[f["quantile"] != 0.10], "0.10"),
        (lambda f: f.iloc[:0], "4 quarters"),
    ],
)
def test_score_fails_and_writes_nothing_when_a_labelled_comparison_is_absent(scored, forecasts, capsys, lacking, named):
    lacking(forecasts).to_parquet(scored / "data" / "eu_growth" / "forecasts.parquet", index=False)

    assert main([*APP, "score"]) == 2

    err = one_error_line(capsys)
    assert named in err and "six labelled comparisons" in err
    assert not (scored / "results").exists()


def test_score_needs_the_forecasts_of_both_panels(scored, capsys):
    (scored / "data" / "eu_growth" / "forecasts_all.parquet").unlink()

    assert main([*APP, "score"]) == 2

    assert "forecasts_all.parquet" in one_error_line(capsys)
    assert not (scored / "results").exists()


def test_report_needs_the_scorecard(scored, capsys):
    assert main([*APP, "report"]) == 2
    assert "score" in one_error_line(capsys)


def test_report_without_series_draws_no_credit_and_leaves_a_readme_without_markers_alone(scored, capsys):
    (scored / "README.md").write_text("# Title\n", encoding="utf-8")
    assert main([*APP, "score"]) == 0

    assert main([*APP, "report"]) == 0  # the packaged registry has no series: the credit chart is empty

    assert (scored / "README.md").read_text(encoding="utf-8") == "# Title\n"
    assert files_under(scored / "results" / "eu_growth") == {*SCORE_FILES, *CHARTS}
    out, err = capsys.readouterr()
    assert err == "" and "no result markers" in out


def test_report_refuses_a_scorecard_without_the_six_labels(scored, capsys):
    assert main([*APP, "score"]) == 0
    path = scored / "results" / "eu_growth" / "scorecard.csv"
    card = pd.read_csv(path)
    card[card["horizon"] == 4].to_csv(path, index=False)

    assert main([*APP, "report"]) == 2

    assert "score" in one_error_line(capsys)
    assert not (scored / "results" / "eu_growth" / "skill.png").exists()


def test_credit_comovement_writes_numbers_for_the_main_panel_and_nothing_else(repo, registry, capsys):
    data = repo / "data" / "eu_growth"
    data.mkdir(parents=True)
    for key, frame in panel_cache(countries=12, quarters=180).items():
        frame.to_parquet(data / f"{key}.parquet", index=False)

    assert main([*APP, "credit-comovement"]) == 0

    assert files_under(repo / "results") == {"eu_growth/credit_comovement.csv"}
    table = pd.read_csv(repo / "results" / "eu_growth" / "credit_comovement.csv")
    assert list(table.columns) == ["country", "period", "n_quarters", "correlation", "mean_abs_gap"]
    main_panel = list(registry.loc[registry["panel"] == "main", "country"].drop_duplicates())
    assert list(table["country"]) == [country for country in main_panel for _ in range(2)]
    assert set(table["period"]) == {"1996-2013", "2014 on"}
    out, err = capsys.readouterr()
    assert err == "" and "credit_comovement.csv" in out and "median" in out


def test_credit_comovement_without_a_cache_names_fetch(repo, registry, capsys):
    assert main([*APP, "credit-comovement"]) == 2
    assert "fetch" in one_error_line(capsys)
    assert not (repo / "results").exists()


def test_credit_comovement_is_not_a_step_of_all():
    assert "credit-comovement" in commands.COMMANDS and "credit-comovement" not in commands.ALL_STEPS


def test_the_report_module_has_its_own_markers():
    assert (report.START_MARKER, report.END_MARKER) == ("<!-- eu-growth:start -->", "<!-- eu-growth:end -->")
    assert us_commands.report.START_MARKER == "<!-- result:start -->"


def test_the_repository_readme_frames_the_second_application_with_an_empty_block():
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    start, end = readme.index(report.START_MARKER), readme.index(report.END_MARKER)
    heading = readme.index("## Second application: growth at risk and the credit perimeter")
    assert readme.index("<!-- result:end -->") < heading < start < end < readme.index("## How to run it")
    if load_registry(commands.REGISTRY_FILE).empty:  # no series yet, so no backtest and nothing to report
        assert readme[start + len(report.START_MARKER) : end].strip() == ""
