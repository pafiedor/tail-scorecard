import re

import numpy as np
import pandas as pd
import pytest
from eu_synthetic import make_cache, make_forecasts, make_registry
from matplotlib.text import Text

from tail_scorecard.eu_growth import commands, report
from tail_scorecard.eu_growth import scoring as eu_scoring
from tail_scorecard.eu_growth.features import credit_change, features
from tail_scorecard.eu_growth.report import (
    CHARTS,
    END_MARKER,
    START_MARKER,
    credit_measures,
    pooled,
    result_markdown,
    write_charts,
)
from tail_scorecard.eu_growth.scoring import LABELLED, SAMPLES, SCORECARD_COLUMNS, TEST_SIZE_COLUMNS, vintage_shares
from tail_scorecard.realtime import latest
from tail_scorecard.us_costs.report import update_readme

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
SHARES = ["share_gdp_vintage", "share_credit_vintage", "share_vintage"]
COUNTRIES = [f"c{i:02d}" for i in range(1, 13)]


def hand_tables(labels=None):
    """A scorecard and a test-size table with the six labelled comparisons and one that is not labelled."""
    labels = labels or {}
    rows, size = [], []
    for horizon in (4, 12):
        for number, (model, benchmark) in enumerate([*LABELLED, ("garch", "stress")]):
            labelled = (model, benchmark) in LABELLED
            for sample in SAMPLES:
                skill = {"full": 0.123, "ex_2020_21": -0.044, "ex_2008_13": np.nan}[sample] + number / 100
                rows.append(
                    {
                        "horizon": horizon,
                        "quantile": 0.10,
                        "model": model,
                        "benchmark": benchmark,
                        "sample": sample,
                        "n_origins": 97,
                        "n_windows": 97 // horizon,
                        "n_countries": 14.5,
                        "skill": skill,
                        "statistic": -1.234,
                        "p": 0.0567 if horizon == 4 else np.nan,
                        "share_gdp_vintage": 0.5,
                        "share_credit_vintage": 0.251,
                        "share_vintage": 0.2,
                        "label": labels.get((horizon, model, benchmark), "does not beat")
                        if labelled and sample == "full"
                        else np.nan,
                    }
                )
            if labelled:
                size.append(
                    {
                        "horizon": horizon,
                        "quantile": 0.10,
                        "model": model,
                        "benchmark": benchmark,
                        "n_origins": 97,
                        "n_countries": 14,
                        "reps": 2000,
                        "seed": 20261230,
                        "rejection_rate": 0.11 if horizon == 4 else np.nan,
                        "critical_value": -1.4 if horizon == 4 else np.nan,
                        "rule": "p < 0.10" if horizon == 4 else "no test",
                    }
                )
    card = pd.DataFrame(rows, columns=[*SCORECARD_COLUMNS[:-1], *SHARES, "label"])
    return card, pd.DataFrame(size, columns=TEST_SIZE_COLUMNS)


def test_the_block_counts_the_labels_and_has_a_row_for_each_of_the_six_comparisons():
    card, size = hand_tables(
        {(4, "bank_credit", "stress"): "beats", (12, "total_credit", "bank_credit"): "beats only with 2008-13"}
    )

    block = result_markdown(card, size)

    lines = block.splitlines()
    assert lines[0] == (
        'Of the 6 labelled comparisons at the 0.10 quantile: 1 "beats", 1 "beats only with 2008-13", '
        '0 "beats only with 2020-21", 0 "beats only with both episodes" and 4 "does not beat".'
    )
    assert "| 4 quarters | `bank_credit` | `stress` | beats | +0.12 | -1.23 | 0.057 | p < 0.10 | -0.04 | n/a |" in lines
    assert (
        "| 12 quarters | `total_credit` | `bank_credit` | beats only with 2008-13 | +0.14 | -1.23 | n/a | no test "
        "| -0.02 | n/a |" in lines
    )
    assert "| 4 quarters | `bank_credit` | `stress` | 24 | 14.5 | 50% | 25% | 20% |" in lines
    assert "| 12 quarters | `total_credit` | `stress` | 8 | 14.5 | 50% | 25% | 20% |" in lines
    tables = [line for line in lines if line.startswith("| 4 quarters") or line.startswith("| 12 quarters")]
    assert len(tables) == 12 and "garch" not in block  # six rows in each of two tables: only what is labelled
    assert "stress index has no archive" in block


def test_the_block_is_refused_without_the_six_labels():
    card, size = hand_tables()
    with pytest.raises(ValueError, match="6"):
        result_markdown(card[card["horizon"] == 4], size)


def with_modes(forecasts):
    return forecasts.assign(gdp_mode="vintage", credit_mode="lagged")


def test_the_block_has_no_country_no_date_and_nothing_from_an_origin_that_is_not_scored_yet(monkeypatch):
    monkeypatch.setattr(eu_scoring, "simulate_size", lambda n_origins, horizon, n_countries: (0.1, -1.3))
    scored = with_modes(make_forecasts(countries=4, origins=40))
    last_scored = scored["origin"].max()
    # four more origins whose outcome is not known yet, with a forecast no model made before
    tail = with_modes(make_forecasts(countries=4, origins=44))
    tail = tail[tail["origin"] > last_scored].assign(outcome=np.nan, forecast=-77.77)
    everything = pd.concat([scored, tail], ignore_index=True)

    block = result_markdown(*commands.scored(everything))

    assert block == result_markdown(*commands.scored(scored))
    assert not re.search(r"\bc\d\d\b", block) and "country" not in block.replace("Median countries", "")
    # no origin, no quarter, no date: the only years are in the names of the two episodes
    assert not re.search(r"(19|20)\d\d", block.replace("2008-13", "").replace("2020-21", ""))


def test_the_pooled_series_are_cross_country_means_by_origin_and_stop_at_the_last_scored_origin():
    forecasts = make_forecasts(countries=3, origins=6, horizons=(4,))
    last = forecasts["origin"].max()
    forecasts.loc[forecasts["origin"] == last, "outcome"] = np.nan  # forecast, not scored yet
    one = (forecasts["country"] == "c02") & (forecasts["origin"] == forecasts["origin"].min())
    forecasts.loc[one & (forecasts["model"] == "bank_credit"), "forecast"] = np.nan

    table = pooled(forecasts)

    assert list(table.columns) == [
        "horizon",
        "origin",
        "n_countries",
        "outcome",
        "stress",
        "bank_credit",
        "total_credit",
    ]
    assert "country" not in table.columns
    assert table["origin"].max() < last and len(table) == 5
    first = table.iloc[0]
    assert first["n_countries"] == 2  # the country that lacks one of the three forecasts is left out of all means
    rows = forecasts[
        (forecasts["origin"] == first["origin"]) & (forecasts["country"] != "c02") & (forecasts["quantile"] == 0.10)
    ]
    assert first["stress"] == pytest.approx(rows.loc[rows["model"] == "stress", "forecast"].mean())
    assert first["outcome"] == pytest.approx(rows.loc[rows["model"] == "stress", "outcome"].mean())
    assert set(table["n_countries"].iloc[1:]) == {3}


def test_pooled_of_no_forecasts_is_empty():
    assert pooled(make_forecasts(countries=2, origins=2).iloc[:0]).empty


@pytest.fixture(scope="module")
def credit():
    return credit_measures(make_cache(countries=12, quarters=60), make_registry())


def test_the_credit_measures_are_the_eight_quarter_changes_of_the_latest_values_for_the_main_panel(credit):
    cache = make_cache(countries=12, quarters=60)
    assert list(credit) == COUNTRIES[:10]  # the two countries left out by rule are not drawn
    bank = latest(cache["bank_c01"])
    assert list(credit["c01"].columns) == ["bank8", "total8"]
    assert credit["c01"]["bank8"].iloc[-1] == pytest.approx(bank.iloc[-1] - bank.iloc[-9])
    assert credit["c01"]["bank8"].iloc[:8].isna().all() and credit["c01"]["bank8"].iloc[8:].notna().all()


def test_the_credit_change_of_the_features_is_the_one_drawn_before_it_is_carried():
    cache = make_cache(countries=1, quarters=40)
    gdp, stress = latest(cache["gdp_c01"]), latest(cache["stress_c01"])
    bank, total = latest(cache["bank_c01"]).iloc[:-3], latest(cache["total_c01"])

    feats = features(gdp, stress, bank, total)

    change = credit_change(bank)
    assert change.index[-1] == bank.index[-1]
    pd.testing.assert_series_equal(feats["bank8"].iloc[:-3], change, check_names=False, check_freq=False)
    assert feats["bank8"].iloc[-3] == feats["bank8"].iloc[-2] == change.iloc[-1]  # carried two quarters
    assert np.isnan(feats["bank8"].iloc[-1])


def scored_forecasts(monkeypatch):
    monkeypatch.setattr(eu_scoring, "simulate_size", lambda n_origins, horizon, n_countries: (0.1, -1.3))
    forecasts = with_modes(make_forecasts(countries=12, origins=40))
    return commands.scored(forecasts)[0], forecasts


def test_three_charts_are_written(credit, tmp_path, monkeypatch):
    card, forecasts = scored_forecasts(monkeypatch)
    out_dir = tmp_path / "results"  # not there yet

    paths = write_charts(card, forecasts, credit, out_dir)

    assert CHARTS == ["credit_measures.png", "skill.png", "forecast_vs_outcome.png"]
    assert paths == [out_dir / name for name in CHARTS]
    for path in paths:
        content = path.read_bytes()
        assert content.startswith(PNG_SIGNATURE) and len(content) > 5000
    assert sorted(path.name for path in out_dir.iterdir()) == sorted(CHARTS)


def test_charts_are_written_when_there_is_nothing_to_draw(tmp_path, monkeypatch):
    card, forecasts = scored_forecasts(monkeypatch)

    paths = write_charts(card.assign(skill=np.nan), forecasts.iloc[:0], {}, tmp_path)

    assert [path.name for path in paths] == CHARTS and all(path.stat().st_size > 2000 for path in paths)


def chart_texts(monkeypatch, card, forecasts, credit, out_dir):
    """The text of each chart as drawn, by file name."""
    figures = {}

    def keep(figure, path):
        figures[path.name] = figure
        return path

    monkeypatch.setattr(report, "_save", keep)
    write_charts(card, forecasts, credit, out_dir)
    texts = {}
    for name, figure in figures.items():
        figure.canvas.draw()
        texts[name] = [text.get_text() for text in figure.findobj(Text) if text.get_text()]
    return texts


def test_the_credit_chart_has_year_labels_under_every_column_and_nowhere_else(credit, tmp_path, monkeypatch):
    card, forecasts = scored_forecasts(monkeypatch)
    figures = {}
    monkeypatch.setattr(report, "_save", lambda figure, path: figures.setdefault(path.name, figure) and path)

    write_charts(card, forecasts, credit, tmp_path)  # ten countries: two full rows of five

    figure = figures["credit_measures.png"]
    figure.canvas.draw()
    drawn = [ax for ax in figure.axes if ax.get_visible()]
    labelled = [ax for ax in drawn if any(t.get_visible() and t.get_text() for t in ax.get_xticklabels())]
    assert len(drawn) == 10 and len(labelled) == 5
    assert sorted(ax.get_title(loc="left") for ax in labelled) == COUNTRIES[5:10]  # the lower row
    assert all(re.fullmatch(r"\d{4}", t.get_text()) for ax in labelled for t in ax.get_xticklabels() if t.get_text())


def test_a_column_of_the_credit_chart_whose_last_row_is_empty_is_labelled_under_its_lowest_panel(tmp_path, monkeypatch):
    card, forecasts = scored_forecasts(monkeypatch)
    seven = credit_measures(make_cache(countries=9, quarters=60), make_registry(9))  # two are left out by rule
    figures = {}
    monkeypatch.setattr(report, "_save", lambda figure, path: figures.setdefault(path.name, figure) and path)

    write_charts(card, forecasts, seven, tmp_path)

    figure = figures["credit_measures.png"]
    figure.canvas.draw()
    drawn = [ax for ax in figure.axes if ax.get_visible()]
    labelled = [ax for ax in drawn if any(t.get_visible() and t.get_text() for t in ax.get_xticklabels())]
    assert len(seven) == 7 and len(drawn) == 7
    # five columns: the first two end in the second row, the other three in the first
    assert sorted(ax.get_title(loc="left") for ax in labelled) == sorted([*list(seven)[5:7], *list(seven)[2:5]])


def test_only_the_credit_chart_names_a_country(credit, tmp_path, monkeypatch):
    card, forecasts = scored_forecasts(monkeypatch)

    texts = chart_texts(monkeypatch, card, forecasts, credit, tmp_path)

    assert set(texts) == set(CHARTS)
    named = {name: [text for text in found if re.search(r"\bc\d\d\b", text)] for name, found in texts.items()}
    assert sorted(named["credit_measures.png"]) == COUNTRIES[:10]
    assert named["skill.png"] == [] and named["forecast_vs_outcome.png"] == []  # pooled, never by country
    assert any("mean" in text for text in texts["forecast_vs_outcome.png"])
    comparisons = [f"`{model}` against `{benchmark}`".replace("`", "") for model, benchmark in LABELLED]
    assert all(any(comparison in text for text in texts["skill.png"]) for comparison in comparisons)


def test_the_block_goes_between_the_markers_of_this_application_only(tmp_path):
    readme = tmp_path / "README.md"
    first = "<!-- result:start -->\nfirst\n<!-- result:end -->"
    readme.write_text(f"# Title\n\n{first}\n\n{START_MARKER}\nold\n{END_MARKER}\n\nAfter.\n", encoding="utf-8")

    update_readme(readme, "new", START_MARKER, END_MARKER)

    assert readme.read_text(encoding="utf-8") == f"# Title\n\n{first}\n\n{START_MARKER}\nnew\n{END_MARKER}\n\nAfter.\n"
    with pytest.raises(ValueError, match="eu-growth:start"):
        readme.write_text("# Title\n", encoding="utf-8")
        update_readme(readme, "new", START_MARKER, END_MARKER)


# the shares of scored forecasts read from vintages


def test_vintage_shares_count_the_scored_forecasts_of_each_comparison_and_sample():
    forecasts = make_forecasts(countries=4, origins=8, horizons=(4,))
    origins = sorted(forecasts["origin"].unique())
    forecasts["gdp_mode"] = np.where(forecasts["origin"] >= origins[2], "vintage", "lagged")
    forecasts["credit_mode"] = np.where(
        (forecasts["origin"] >= origins[4]) & (forecasts["country"] != "c01"), "vintage", "lagged"
    )
    forecasts.loc[forecasts["origin"] == origins[7], "outcome"] = np.nan  # not scored: not counted
    lost = (forecasts["origin"] == origins[6]) & (forecasts["country"] == "c04") & (forecasts["model"] == "garch")
    forecasts.loc[lost, "forecast"] = np.nan

    shares = vintage_shares(forecasts)

    assert list(shares.columns) == ["horizon", "quantile", "model", "benchmark", "sample", *SHARES]
    card, _ = eu_scoring.scorecard(forecasts)
    keys = ["horizon", "quantile", "model", "benchmark", "sample"]
    assert shares[keys].values.tolist() == card[keys].values.tolist()  # row for row, the scorecard's
    row = shares[(shares["model"] == "bank_credit") & (shares["benchmark"] == "stress") & (shares["sample"] == "full")]
    row = row[np.isclose(row["quantile"], 0.10)].iloc[0]
    assert row["share_gdp_vintage"] == pytest.approx(5 / 7)  # origins 2 to 6 of the 7 scored
    assert row["share_credit_vintage"] == pytest.approx(3 * 3 / 28)  # origins 4 to 6, three of four countries
    assert row["share_vintage"] == pytest.approx(9 / 28)
    garch = shares[(shares["model"] == "garch") & (shares["benchmark"] == "stress") & (shares["sample"] == "full")]
    assert garch.iloc[0]["share_gdp_vintage"] == pytest.approx(19 / 27)  # one scored pair fewer, a vintage one
    absent = vintage_shares(forecasts[forecasts["model"] != "total_credit"])
    assert absent.loc[absent["model"] == "total_credit", SHARES].isna().all().all()
