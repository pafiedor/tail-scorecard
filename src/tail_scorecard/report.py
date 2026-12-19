"""The report: the verdict table, the README's result block and the three charts, all from the scorecard."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from tail_scorecard.verdict import verdict

HORIZON = 12
QUANTILES = (0.9, 0.95)
MODELS = ("signals", "signals_supply", "garch")
BENCHMARK = "own_history"
SUPPLY_MODEL = "signals_supply"
VERDICTS = ("beats", "beats only in 2021-22", "does not beat")
VERDICT_COLUMNS = [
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

START_MARKER = "<!-- result:start -->"
END_MARKER = "<!-- result:end -->"
SUPPLY_MARK = "†"
SUPPLY_WARNING = (
    f"{SUPPLY_MARK} The supply-chain index has no vintages and is revised, so results using it are pseudo-real-time."
)

CHART_QUANTILE = 0.9
CHART_FAMILY = "property"
INK = "#191919"
MUTED = "#666666"
GRID = "#dddddd"
# One colour per model, the same in every chart.
MODEL_COLOURS = {
    "unconditional": "#257de0",
    "own_history": "#f47230",
    "signals": "#00b894",
    "signals_supply": "#f2a600",
    "garch": "#ee7fac",
}
DPI = 150


def verdict_table(scorecard: pd.DataFrame) -> pd.DataFrame:
    """The reading rules applied to the scorecard: one row per target, tail quantile and model under test.

    Only the 12-month horizon, the quantiles 0.9 and 0.95 and the models `signals`, `signals_supply` and
    `garch`, each against `own_history`. `skill` and `p_value` are those of the full sample, as are `n_windows`
    and `exceedances`; `skill_ex_2021_22` is the skill with 2021-22 left out.
    """
    skill, p_value = f"skill_vs_{BENCHMARK}", f"dm_p_vs_{BENCHMARK}"
    wanted = scorecard[scorecard["horizon"] == HORIZON]
    full = wanted[wanted["sample"] == "full"]
    without = wanted[wanted["sample"] == "ex_2021_22"]
    rows = []
    for target in full["target"].drop_duplicates():
        for quantile in QUANTILES:
            for model in MODELS:
                mine = (full["target"] == target) & (full["quantile"] == quantile) & (full["model"] == model)
                if not mine.any():
                    continue
                row = full[mine].iloc[0]
                ex = without[
                    (without["target"] == target) & (without["quantile"] == quantile) & (without["model"] == model)
                ]
                skill_ex = float(ex[skill].iloc[0]) if len(ex) else np.nan
                rows.append(
                    {
                        "target": target,
                        "family": row["family"],
                        "horizon": HORIZON,
                        "quantile": quantile,
                        "model": model,
                        "verdict": verdict(float(row[skill]), float(row[p_value]), skill_ex),
                        "skill": float(row[skill]),
                        "p_value": float(row[p_value]),
                        "skill_ex_2021_22": skill_ex,
                        "n_windows": int(row["n_windows"]),
                        "exceedances": int(row["exceedances"]),
                    }
                )
    return pd.DataFrame(rows, columns=VERDICT_COLUMNS)


def _number(value: float, pattern: str) -> str:
    return "n/a" if pd.isna(value) else format(value, pattern)


def result_markdown(scorecard: pd.DataFrame, notes: pd.DataFrame) -> str:
    """The README's result block: the verdict table, the count of verdicts, the dropped targets, the warning.

    A result that uses the supply-chain index carries a mark, explained under the table.
    """
    table = verdict_table(scorecard)
    lines = [
        f"| Target | Quantile | Model | Against `{BENCHMARK}` | Skill | p-value | Skill without 2021-22 "
        "| Windows | Exceedances |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in table.itertuples(index=False):
        model = f"`{row.model}` {SUPPLY_MARK}" if row.model == SUPPLY_MODEL else f"`{row.model}`"
        cells = [
            f"`{row.target}`",
            f"{row.quantile:g}",
            model,
            row.verdict,
            _number(row.skill, "+.2f"),
            _number(row.p_value, ".3f"),
            _number(row.skill_ex_2021_22, "+.2f"),
            str(row.n_windows),
            str(row.exceedances),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    counts = [f'{int((table["verdict"] == name).sum())} "{name}"' for name in VERDICTS]
    paragraphs = [
        "\n".join(lines),
        f"Of the {len(table)} comparisons with `{BENCHMARK}` at the {HORIZON}-month horizon: "
        f"{counts[0]}, {counts[1]} and {counts[2]}.",
    ]
    dropped = [f"`{note.target}` was {note.note}." for note in notes.itertuples(index=False)]
    if dropped:
        paragraphs.append(" ".join(dropped))
    if (table["model"] == SUPPLY_MODEL).any():
        paragraphs.append(SUPPLY_WARNING)
    return "\n\n".join(paragraphs)


def update_readme(readme: Path, block: str) -> None:
    """Replace the text between the result markers of `readme` with `block`; everything else stays as it is."""
    text = Path(readme).read_text(encoding="utf-8")
    start, end = text.find(START_MARKER), text.find(END_MARKER)
    if start < 0 or end < start:
        raise ValueError(f"{readme} lacks the markers {START_MARKER} and {END_MARKER}")
    before, after = text[: start + len(START_MARKER)], text[end:]
    Path(readme).write_text(f"{before}\n{block}\n{after}", encoding="utf-8")


def _figure(width: float, height: float, columns: int = 1):
    figure = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, columns, sharey=True, squeeze=False)[0]
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.grid(True, axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    return figure, axes


def _save(figure: Figure, path: Path) -> Path:
    figure.savefig(path, dpi=DPI)
    return path


def _skill_chart(table: pd.DataFrame, path: Path) -> Path:
    """Full-sample skill against the benchmark: a row per target, a bar per model, a panel per quantile."""
    targets = list(table["target"].drop_duplicates())
    figure, axes = _figure(10, 2.2 + 0.7 * len(targets), len(QUANTILES))
    thickness = 0.8 / len(MODELS)
    for ax, quantile in zip(axes, QUANTILES, strict=True):
        panel = table[table["quantile"] == quantile]
        for position, model in enumerate(MODELS):
            rows = panel[(panel["model"] == model) & panel["skill"].notna()]
            offset = (position - (len(MODELS) - 1) / 2) * thickness
            where = [targets.index(target) + offset for target in rows["target"]]
            ax.barh(where, rows["skill"], height=thickness * 0.9, color=MODEL_COLOURS[model], label=model)
        ax.axvline(0, color=INK, linewidth=0.8)
        ax.set_title(f"{quantile:g} quantile", fontsize=9, color=INK, loc="left")
        ax.set_xlabel(f"skill against {BENCHMARK} (above zero: lower loss)", fontsize=8, color=MUTED)
    axes[0].set_yticks(range(len(targets)), targets)
    axes[0].set_ylim(max(len(targets), 1) - 0.5, -0.5)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=len(MODELS), frameon=False)
    figure.suptitle(f"Skill by target and model, {HORIZON} months ahead, full sample", fontsize=11, color=INK)
    return _save(figure, path)


def _episode_chart(table: pd.DataFrame, path: Path) -> Path:
    """Skill in the full sample and with 2021-22 left out: a row per target and model, a panel per quantile."""
    pairs = list(table[["target", "model"]].drop_duplicates().itertuples(index=False, name=None))
    figure, axes = _figure(10, 2.2 + 0.3 * len(pairs), len(QUANTILES))
    for ax, quantile in zip(axes, QUANTILES, strict=True):
        panel = table[table["quantile"] == quantile]
        where = [pairs.index(pair) for pair in zip(panel["target"], panel["model"], strict=True)]
        full, without = panel["skill"].to_numpy(), panel["skill_ex_2021_22"].to_numpy()
        ax.hlines(where, full, without, color=MUTED, linewidth=1)
        ax.scatter(without, where, s=80, facecolor="white", edgecolor=INK, zorder=3, label="without 2021-22")
        ax.scatter(full, where, s=20, color=INK, zorder=4, label="full sample")  # stays visible where they agree
        ax.axvline(0, color=INK, linewidth=0.8)
        ax.set_title(f"{quantile:g} quantile", fontsize=9, color=INK, loc="left")
        ax.set_xlabel(f"skill against {BENCHMARK} (above zero: lower loss)", fontsize=8, color=MUTED)
    axes[0].set_yticks(range(len(pairs)), [f"{target}: {model}" for target, model in pairs])
    axes[0].set_ylim(max(len(pairs), 1) - 0.5, -0.5)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
    figure.suptitle(f"Skill with and without 2021-22, {HORIZON} months ahead", fontsize=11, color=INK)
    return _save(figure, path)


def _forecast_chart(forecasts: pd.DataFrame, path: Path) -> Path:
    """The 0.9 forecasts of every model and the outcome, 12 months ahead, for the first property target."""
    rows = forecasts[(forecasts["horizon"] == HORIZON) & (forecasts["quantile"] == CHART_QUANTILE)]
    of_family = rows[rows["family"] == CHART_FAMILY]
    rows = of_family if len(of_family) else rows
    target = rows["target"].iloc[0] if len(rows) else "no target"
    rows = rows[rows["target"] == target].sort_values("outcome_month")
    figure, (ax,) = _figure(10, 5)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    for model, colour in MODEL_COLOURS.items():
        mine = rows[rows["model"] == model]
        ax.plot(mine["outcome_month"], mine["forecast"], color=colour, linewidth=1.5, label=f"{model} forecast")
    outcome = rows.drop_duplicates("outcome_month")
    ax.plot(outcome["outcome_month"], outcome["outcome"], color=INK, linewidth=2, label="outcome")
    ax.set_ylabel(f"log change over {HORIZON} months, per cent", fontsize=8, color=MUTED)
    ax.set_xlabel("month the change ends in", fontsize=8, color=MUTED)
    figure.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    figure.suptitle(
        f"{target}: {CHART_QUANTILE:g} quantile forecasts and the outcome, {HORIZON} months ahead",
        fontsize=11,
        color=INK,
    )
    return _save(figure, path)


def write_charts(scorecard: pd.DataFrame, forecasts: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Write the three charts into `out_dir` and return their paths.

    `forecasts` are the backtest's with `outcome` attached. `forecast_vs_outcome.png` shows the first target of
    the property family, or the first target when there is none. A missing skill or forecast is left blank.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table = verdict_table(scorecard)
    return [
        _skill_chart(table, out_dir / "skill.png"),
        _forecast_chart(forecasts, out_dir / "forecast_vs_outcome.png"),
        _episode_chart(table, out_dir / "skill_with_and_without_2021_22.png"),
    ]
