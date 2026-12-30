import numpy as np
import pandas as pd
import pytest
from matplotlib.text import Text
from synthetic import START, make_cache, make_registry

from tail_scorecard.scoring import SCORECARD_COLUMNS, scorecard
from tail_scorecard.us_costs import report
from tail_scorecard.us_costs.backtest import attach_outcomes, run_backtest
from tail_scorecard.us_costs.report import (
    SUPPLY_MARK,
    SUPPLY_WARNING,
    result_markdown,
    update_readme,
    verdict_table,
    write_charts,
)

T0 = (START.to_period("M") + 279).end_time.normalize()
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
CHARTS = ["skill.png", "forecast_vs_outcome.png", "skill_with_and_without_2021_22.png"]
NO_NOTES = pd.DataFrame(columns=["target", "note"])


def score_rows(target, model, skill_full, p_full, skill_ex, quantile=0.9, horizon=12, family="property"):
    """The two scorecard rows, full sample and without 2021-22, of one model on one target."""
    shared = {"target": target, "family": family, "horizon": horizon, "quantile": quantile, "model": model}
    return [
        {
            **shared,
            "sample": "full",
            "n_windows": 10,
            "exceedances": 7,
            "skill_vs_own_history": skill_full,
            "dm_p_vs_own_history": p_full,
        },
        {
            **shared,
            "sample": "ex_2021_22",
            "n_windows": 8,
            "exceedances": 3,
            "skill_vs_own_history": skill_ex,
            "dm_p_vs_own_history": 0.9,
        },
    ]


def hand_scorecard(*rows):
    return pd.DataFrame([row for pair in rows for row in pair], columns=SCORECARD_COLUMNS)


def test_verdict_table_applies_the_reading_rules():
    card = hand_scorecard(
        score_rows("t1", "signals", 0.20, 0.01, 0.10),
        score_rows("t2", "signals", 0.20, 0.01, -0.10),
        score_rows("t3", "signals", 0.20, 0.50, 0.10),
        score_rows("t1", "signals", 0.90, 0.01, 0.90, horizon=3),  # not the 12-month horizon
        score_rows("t1", "signals", 0.90, 0.01, 0.90, quantile=0.5),  # not a tail quantile
        score_rows("t1", "unconditional", 0.90, 0.01, 0.90),  # not a model under test
        score_rows("t1", "own_history", np.nan, np.nan, np.nan),  # the benchmark itself
    )

    table = verdict_table(card)

    assert list(table.columns) == [
        "target",
        "family",
        "horizon",
        "quantile",
        "model",
        "verdict",
        "skill",
        "p_value",
        "skill_ex_2021_22",
        "n_windows",
        "exceedances",
    ]
    assert list(table["target"]) == ["t1", "t2", "t3"]
    assert list(table["verdict"]) == ["beats", "beats only in 2021-22", "does not beat"]
    assert set(table["horizon"]) == {12}
    first = table.iloc[0]
    assert (first["family"], first["quantile"], first["model"]) == ("property", 0.9, "signals")
    assert (first["skill"], first["p_value"], first["skill_ex_2021_22"]) == (0.20, 0.01, 0.10)
    assert (first["n_windows"], first["exceedances"]) == (10, 7)  # those of the full sample


def test_verdict_table_covers_both_tail_quantiles_and_the_three_models():
    card = hand_scorecard(
        *(
            score_rows("t1", model, 0.2, 0.01, 0.1, quantile=quantile)
            for quantile in (0.95, 0.9)
            for model in ("garch", "signals_supply", "signals")
        )
    )

    table = verdict_table(card)

    assert list(zip(table["quantile"], table["model"], strict=True)) == [
        (0.9, "signals"),
        (0.9, "signals_supply"),
        (0.9, "garch"),
        (0.95, "signals"),
        (0.95, "signals_supply"),
        (0.95, "garch"),
    ]


def test_verdict_is_does_not_beat_when_the_skill_is_missing():
    table = verdict_table(hand_scorecard(score_rows("t1", "garch", np.nan, np.nan, np.nan)))

    assert list(table["verdict"]) == ["does not beat"]


def test_result_names_dropped_targets_and_flags_supply_chain_results():
    card = hand_scorecard(
        score_rows("t1", "signals", 0.20, 0.01, 0.10),
        score_rows("t1", "signals_supply", 0.20, 0.01, -0.10),
        score_rows("t1", "garch", -0.30, 0.80, np.nan),
    )
    notes = pd.DataFrame(
        [
            {"target": "short_one", "note": "dropped: 200 months of history, 360 needed"},
            {"target": "absent_one", "note": "dropped: not in the cache"},
        ]
    )

    text = result_markdown(card, notes)
    lines = text.splitlines()

    assert "`short_one` was dropped: 200 months of history, 360 needed." in text
    assert "`absent_one` was dropped: not in the cache." in text
    assert '1 "beats", 1 "beats only in 2021-22" and 1 "does not beat"' in text
    (supply_row,) = [line for line in lines if line.startswith("|") and "signals_supply" in line]
    (signals_row,) = [line for line in lines if line.startswith("|") and "`signals`" in line]
    assert "†" in supply_row and "beats only in 2021-22" in supply_row
    assert "†" not in signals_row and "| beats |" in signals_row
    (warning,) = [line for line in lines if line.startswith("†")]
    assert "supply-chain index has no vintages and is revised" in warning
    assert "pseudo-real-time" in warning
    (garch_row,) = [line for line in lines if line.startswith("|") and "garch" in line]
    assert "nan" not in garch_row.lower()


def test_result_has_no_supply_chain_warning_without_supply_chain_results():
    text = result_markdown(hand_scorecard(score_rows("t1", "signals", 0.20, 0.01, 0.10)), NO_NOTES)

    assert "†" not in text
    assert "pseudo-real-time" not in text
    assert "dropped" not in text


def test_the_count_of_verdicts_comes_before_the_table():
    card = hand_scorecard(
        score_rows("t1", "signals", 0.20, 0.01, 0.10),
        score_rows("t1", "signals_supply", 0.20, 0.01, -0.10),
    )

    paragraphs = result_markdown(card, NO_NOTES).split("\n\n")

    assert paragraphs[0] == (
        'Of the 2 comparisons with `own_history` at the 12-month horizon: 1 "beats", 1 "beats only in 2021-22" '
        'and 0 "does not beat".'
    )
    assert paragraphs[1].startswith("| Target |")
    assert paragraphs[2].startswith("†")
    assert len(paragraphs) == 3


def mixed_scorecard():
    return hand_scorecard(
        score_rows("t1", "signals_supply", 0.20, 0.01, 0.10),  # beats
        score_rows("t1", "garch", 0.20, 0.01, 0.10),  # beats, but not with the index
        score_rows("t2", "signals_supply", 0.20, 0.01, -0.10),  # beats only in 2021-22
        score_rows("t3", "signals_supply", -0.20, 0.90, 0.10),  # does not beat
        score_rows("t3", "signals_supply", 0.30, 0.02, 0.20, quantile=0.95),  # beats
    )


def test_supply_chain_beats_are_marked_when_the_same_rows_check_exists():
    plain = result_markdown(mixed_scorecard(), NO_NOTES)
    marked = result_markdown(mixed_scorecard(), NO_NOTES, same_rows_checked=True)

    assert "‡" not in plain
    rows = [line for line in marked.splitlines() if line.startswith("|") and "‡" in line]
    assert [line.split(" | ")[:4] for line in rows] == [
        ["| `t1`", "0.9", "`signals_supply` † ‡", "beats"],
        ["| `t3`", "0.95", "`signals_supply` † ‡", "beats"],
    ]
    (footnote,) = [line for line in marked.splitlines() if line.startswith("‡")]
    assert '"A check made after the result"' in footnote
    assert "same-rows check" in footnote
    assert "added after the scorecard was read" in footnote
    assert "changes no label" in footnote
    assert marked.split("\n\n")[-1] == footnote  # under the supply-chain warning
    assert marked.replace(" ‡", "").replace("\n\n" + footnote, "") == plain  # nothing else differs: no label does


def test_no_same_rows_footnote_without_a_supply_chain_beat():
    card = hand_scorecard(
        score_rows("t1", "garch", 0.20, 0.01, 0.10),
        score_rows("t2", "signals_supply", 0.20, 0.01, -0.10),
    )

    assert "‡" not in result_markdown(card, NO_NOTES, same_rows_checked=True)


def test_update_readme_replaces_only_the_marked_block(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(
        "# Title\n\nBefore.\n\n<!-- result:start -->\nold result\n<!-- result:end -->\n\nAfter.\n", encoding="utf-8"
    )

    update_readme(readme, "new result\n\nsecond paragraph")

    expected = (
        "# Title\n\nBefore.\n\n<!-- result:start -->\nnew result\n\nsecond paragraph\n<!-- result:end -->\n\nAfter.\n"
    )
    assert readme.read_text(encoding="utf-8") == expected
    update_readme(readme, "new result\n\nsecond paragraph")
    assert readme.read_text(encoding="utf-8") == expected


def test_update_readme_refuses_a_file_without_the_markers(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("# Title\n", encoding="utf-8")

    with pytest.raises(ValueError, match="result:start"):
        update_readme(readme, "new result")
    assert readme.read_text(encoding="utf-8") == "# Title\n"


@pytest.fixture(scope="module")
def synthetic_run():
    cache = make_cache()
    forecasts, _ = run_backtest(cache, make_registry(), targets=["target_a"], last_origin=T0)
    forecasts = attach_outcomes(forecasts, cache)
    return scorecard(forecasts), forecasts


def assert_charts(paths, out_dir):
    assert paths == [out_dir / name for name in CHARTS]
    for path in paths:
        content = path.read_bytes()
        assert content.startswith(PNG_SIGNATURE)
        assert len(content) > 5000


def test_charts_are_written(synthetic_run, tmp_path):
    card, forecasts = synthetic_run
    out_dir = tmp_path / "results"  # not there yet

    assert_charts(write_charts(card, forecasts, out_dir), out_dir)


def test_charts_are_written_when_skills_are_missing(synthetic_run, tmp_path):
    card, forecasts = synthetic_run
    card = card.assign(skill_vs_own_history=np.nan, dm_p_vs_own_history=np.nan)
    forecasts = forecasts.assign(forecast=np.nan)

    assert_charts(write_charts(card, forecasts, tmp_path), tmp_path)


def test_charts_are_written_when_nothing_was_forecast(synthetic_run, tmp_path):
    card, forecasts = synthetic_run

    assert_charts(write_charts(card.iloc[:0], forecasts.iloc[:0], tmp_path), tmp_path)


def chart_texts(monkeypatch, card, forecasts, out_dir):
    """The text of each chart as drawn: every label, tick label, legend entry, title and footnote, by file name."""
    figures = {}

    def keep(figure, path):
        figures[path.name] = figure
        return path

    monkeypatch.setattr(report, "_save", keep)
    write_charts(card, forecasts, out_dir)
    texts = {}
    for name, figure in figures.items():
        figure.canvas.draw()
        texts[name] = [text.get_text() for text in figure.findobj(Text) if text.get_text()]
    return texts


def test_every_chart_marks_the_supply_chain_model_and_carries_the_warning(synthetic_run, tmp_path, monkeypatch):
    card, forecasts = synthetic_run

    texts = chart_texts(monkeypatch, card, forecasts, tmp_path)

    assert set(texts) == set(CHARTS)
    for name, found in texts.items():
        assert SUPPLY_WARNING in found, name
        named = [text for text in found if "signals_supply" in text]
        assert named, name
        assert all(SUPPLY_MARK in text for text in named), name
        assert not any(SUPPLY_MARK in text for text in found if "signals_supply" not in text and text != SUPPLY_WARNING)


def test_charts_without_supply_chain_results_have_no_warning(synthetic_run, tmp_path, monkeypatch):
    card, forecasts = synthetic_run
    card = card[card["model"] != "signals_supply"]
    forecasts = forecasts[forecasts["model"] != "signals_supply"]

    texts = chart_texts(monkeypatch, card, forecasts, tmp_path)

    for name, found in texts.items():
        assert not any(SUPPLY_MARK in text or "signals_supply" in text for text in found), name
