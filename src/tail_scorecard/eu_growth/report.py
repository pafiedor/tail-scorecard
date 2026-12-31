"""The report of eu-growth: the README's result block and three charts.

Nothing here shows a forecast for a country. The block and the skill chart are about the six labelled
comparisons; the forecast chart is pooled across countries and stops at the last origin that is scored; the
credit chart shows data, not forecasts, and is a picture only: the derived credit series are written nowhere.
"""

from pathlib import Path

import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.dates import DateFormatter, YearLocator
from matplotlib.figure import Figure

from tail_scorecard.eu_growth.backtest import HORIZONS, kept_countries
from tail_scorecard.eu_growth.features import CREDIT_CHANGE_QUARTERS, credit_change
from tail_scorecard.eu_growth.scoring import LABEL_QUANTILE, LABELLED, SAMPLES
from tail_scorecard.eu_growth.verdict import LABELS
from tail_scorecard.realtime import latest
from tail_scorecard.us_costs.report import DPI, GRID, INK, MUTED, update_readme

__all__ = ["CHARTS", "credit_measures", "pooled", "result_markdown", "update_readme", "write_charts"]

START_MARKER = "<!-- eu-growth:start -->"
END_MARKER = "<!-- eu-growth:end -->"
CHARTS = ["credit_measures.png", "skill.png", "forecast_vs_outcome.png"]

POOLED_MODELS = ("stress", "bank_credit", "total_credit")  # the models of the labelled comparisons
POOLED_COLUMNS = ["horizon", "origin", "n_countries", "outcome", *POOLED_MODELS]
COMPARISON = ["horizon", "model", "benchmark"]
N_LABELLED = len(HORIZONS) * len(LABELLED)
SHARE_NOTE = (
    "Windows are those that do not overlap: the origins scored, divided by the horizon. The last three columns "
    "are shares of the scored forecasts of the full sample: those whose GDP, those whose two credit ratios, and "
    "those whose GDP and credit ratios alike were read as they stood at the origin. The others use the latest, "
    "revised values with a publication lag. The stress index has no archive and is read that way in every "
    "forecast; so is GDP, which comes from the OECD without an archive. No forecast is real time in all of its "
    "inputs."
)

# One colour per model, the same in every chart; bank credit and total credit keep theirs in the credit chart.
MODEL_COLOURS = {"stress": "#257de0", "bank_credit": "#f47230", "total_credit": "#00b894"}
CREDIT_LINES = {"bank8": ("bank credit", "bank_credit"), "total8": ("credit from all lenders", "total_credit")}
# A marker per sample, told apart by shape and fill.
SAMPLE_MARKERS = {
    "full": {"label": "full sample", "marker": "o", "s": 28, "facecolor": INK, "zorder": 4},
    "ex_2020_21": {"label": "without 2020-21", "marker": "o", "s": 90, "facecolor": "none", "zorder": 3},
    "ex_2008_13": {"label": "without 2008-13", "marker": "s", "s": 90, "facecolor": "none", "zorder": 3},
}
CREDIT_COLUMNS = 5  # panels in a row of the credit chart
CREDIT_TICK_YEARS = 20


def _number(value: float, pattern: str) -> str:
    return "n/a" if pd.isna(value) else format(value, pattern)


def _labelled(scorecard: pd.DataFrame) -> pd.DataFrame:
    """The six labelled rows of the scorecard, in its order, with the skill of the two reduced samples beside."""
    rows = scorecard[scorecard["label"].notna()]
    if len(rows) != N_LABELLED:
        raise ValueError(f"the scorecard has {len(rows)} labelled comparisons, not {N_LABELLED}")
    at_quantile = scorecard[(scorecard["quantile"] - LABEL_QUANTILE).abs() < 1e-9]
    for sample in SAMPLES[1:]:
        reduced = at_quantile.loc[at_quantile["sample"] == sample, [*COMPARISON, "skill"]]
        rows = rows.merge(reduced.rename(columns={"skill": f"skill_{sample}"}), on=COMPARISON, how="left")
    return rows


def result_markdown(scorecard: pd.DataFrame, test_size: pd.DataFrame) -> str:
    """The README's result block: the count of labels and two tables of the six labelled comparisons.

    The first table has the label, the skill, the statistic and the p-value of the full sample, the rule the
    measured size of the test selected (from `test_size`), and the skill of the two reduced samples. The second
    has the windows, the median number of countries at an origin, and the shares of scored forecasts read from
    vintages. It names no country and no origin. A scorecard without the six labels is refused.
    """
    rows = _labelled(scorecard).merge(test_size[[*COMPARISON, "rule"]], on=COMPARISON, how="left")
    counts = [f'{int((rows["label"] == name).sum())} "{name}"' for name in LABELS]
    result = [
        "| Horizon | Model | Against | Label | Skill | Statistic | p-value | Rule of the test "
        "| Skill without 2020-21 | Skill without 2008-13 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    support = [
        "| Horizon | Model | Against | Windows | Median countries | GDP from vintages | Credit from vintages "
        "| Both from vintages |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows.itertuples(index=False):
        comparison = [f"{row.horizon} quarters", f"`{row.model}`", f"`{row.benchmark}`"]
        cells = [
            row.label,
            _number(row.skill, "+.2f"),
            _number(row.statistic, "+.2f"),
            _number(row.p, ".3f"),
            "n/a" if pd.isna(row.rule) else row.rule,
            _number(row.skill_ex_2020_21, "+.2f"),
            _number(row.skill_ex_2008_13, "+.2f"),
        ]
        result.append("| " + " | ".join([*comparison, *cells]) + " |")
        cells = [
            str(int(row.n_windows)),
            _number(row.n_countries, "g"),
            _number(row.share_gdp_vintage, ".0%"),
            _number(row.share_credit_vintage, ".0%"),
            _number(row.share_vintage, ".0%"),
        ]
        support.append("| " + " | ".join([*comparison, *cells]) + " |")
    paragraphs = [
        f"Of the {len(rows)} labelled comparisons at the {LABEL_QUANTILE:.2f} quantile: "
        f"{', '.join(counts[:-1])} and {counts[-1]}.",
        "\n".join(result),
        "\n".join(support),
        SHARE_NOTE,
    ]
    return "\n\n".join(paragraphs)


def pooled(forecasts: pd.DataFrame) -> pd.DataFrame:
    """The cross-country mean, by horizon and origin, of the 0.10 forecasts of the labelled models and of the outcome.

    The means at an origin are over the same countries: those for which the outcome is known and each of the
    three models has a forecast, `n_countries` of them. An origin with no such country has no row, so nothing
    is shown for an origin that is not scored yet, and nothing by country.
    """
    rows = forecasts[(forecasts["quantile"] - LABEL_QUANTILE).abs() < 1e-9]
    rows = rows[rows["model"].isin(POOLED_MODELS)].dropna(subset=["forecast", "outcome"])
    keys = ["horizon", "origin", "country"]
    wide = rows.pivot(index=keys, columns="model", values="forecast").reindex(columns=list(POOLED_MODELS)).dropna()
    wide["outcome"] = rows.drop_duplicates(keys).set_index(keys)["outcome"]
    by_origin = wide.groupby(level=["horizon", "origin"])
    table = by_origin.mean()
    table["n_countries"] = by_origin.size()
    return table.reset_index()[POOLED_COLUMNS]


def credit_measures(cache: dict[str, pd.DataFrame], registry: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The two credit measures of each country of the main panel, by quarter: `bank8` and `total8`.

    Each is the 8-quarter change of the latest values of its ratio, in points, with nothing carried. The
    countries are those of the main panel whose four series are in the cache, in the registry's order.
    """
    kept, _ = kept_countries(cache, registry, "main")
    measures = {}
    for country, keys in kept.items():
        changes = {
            name: credit_change(latest(cache[keys[role]]).dropna())
            for name, role in (("bank8", "bank"), ("total8", "total"))
        }
        measures[country] = pd.DataFrame(changes)
    return measures


def _styled(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _figure(width: float, height: float, rows: int = 1, columns: int = 1, **shared):
    figure = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(rows, columns, squeeze=False, **shared)
    for ax in axes.flat:
        _styled(ax)
    return figure, axes


def _legend(figure: Figure, ax, columns: int) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        figure.legend(handles, labels, loc="outside lower center", ncols=columns, frameon=False, fontsize=9)


def _save(figure: Figure, path: Path) -> Path:
    figure.savefig(path, dpi=DPI)
    return path


def _credit_chart(credit: dict[str, pd.DataFrame], path: Path) -> Path:
    """The two credit measures of each country, a small panel per country on common scales."""
    columns = min(CREDIT_COLUMNS, max(len(credit), 1))
    rows = max(-(-len(credit) // columns), 1)
    figure, axes = _figure(2.1 * columns + 0.5, 1.6 * rows + 1.3, rows, columns, sharex=True, sharey=True)
    for ax in axes.flat[len(credit) :]:
        ax.set_visible(False)
    for ax, (country, measures) in zip(axes.flat, credit.items(), strict=False):
        for name, (label, model) in CREDIT_LINES.items():
            ax.plot(measures.index, measures[name], color=MODEL_COLOURS[model], linewidth=1.3, label=label)
        ax.axhline(0, color=INK, linewidth=0.6)
        ax.set_title(country, fontsize=9, color=INK, loc="left")
        ax.xaxis.set_major_locator(YearLocator(CREDIT_TICK_YEARS))
        ax.xaxis.set_major_formatter(DateFormatter("%Y"))
    # the years are shared: they are written once under every column, under its lowest panel
    for column in range(columns):
        drawn = [ax for ax in axes[:, column] if ax.get_visible()]
        for ax in drawn:
            ax.tick_params(axis="x", labelbottom=ax is drawn[-1])
    if not credit:
        axes[0, 0].set_visible(True)
        axes[0, 0].text(0.5, 0.5, "no credit series in the cache", ha="center", va="center", color=MUTED, fontsize=9)
    figure.supylabel("points of GDP", fontsize=8, color=MUTED)
    _legend(figure, axes[0, 0], 2)
    figure.suptitle(
        f"Credit to the private non-financial sector, % of GDP: change over {CREDIT_CHANGE_QUARTERS} quarters, "
        "latest values",
        fontsize=11,
        color=INK,
    )
    return _save(figure, path)


def _skill_chart(scorecard: pd.DataFrame, path: Path) -> Path:
    """Skill of the labelled comparisons in the three samples: a row per comparison, a panel per horizon."""
    rows = scorecard[(scorecard["quantile"] - LABEL_QUANTILE).abs() < 1e-9]
    names = [f"{model} against {benchmark}" for model, benchmark in LABELLED]
    figure, axes = _figure(10, 3.4, 1, len(HORIZONS), sharey=True)
    for ax, horizon in zip(axes[0], HORIZONS, strict=True):
        panel = rows[rows["horizon"] == horizon].set_index(["model", "benchmark", "sample"])["skill"]
        skills = pd.DataFrame(
            [[panel.get((*pair, sample), float("nan")) for sample in SAMPLES] for pair in LABELLED], columns=SAMPLES
        )
        where = list(range(len(LABELLED)))
        ax.hlines(where, skills.min(axis=1), skills.max(axis=1), color=MUTED, linewidth=1)
        for sample, style in SAMPLE_MARKERS.items():
            ax.scatter(skills[sample], where, edgecolor=INK, **style)
        ax.axvline(0, color=INK, linewidth=0.8)
        ax.grid(False, axis="y")
        ax.set_title(f"{horizon} quarters ahead", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("skill (above zero: lower loss than the benchmark)", fontsize=8, color=MUTED)
    axes[0, 0].set_yticks(range(len(names)), names)
    axes[0, 0].set_ylim(len(names) - 0.5, -0.5)
    _legend(figure, axes[0, 0], len(SAMPLES))
    figure.suptitle(
        f"Skill of the six labelled comparisons at the {LABEL_QUANTILE:.2f} quantile, in the three samples",
        fontsize=11,
        color=INK,
    )
    return _save(figure, path)


def _forecast_chart(forecasts: pd.DataFrame, path: Path) -> Path:
    """The pooled forecasts and the pooled outcome by origin, a panel per horizon."""
    table = pooled(forecasts)
    figure, axes = _figure(10, 6.5, len(HORIZONS), 1, sharex=True)
    for ax, horizon in zip(axes[:, 0], HORIZONS, strict=True):
        panel = table[table["horizon"] == horizon]
        for model in POOLED_MODELS:
            ax.plot(panel["origin"], panel[model], color=MODEL_COLOURS[model], linewidth=1.5, label=f"{model} forecast")
        ax.plot(panel["origin"], panel["outcome"], color=INK, linewidth=2, label="outcome")
        ax.set_title(f"{horizon} quarters ahead", fontsize=9, color=INK, loc="left")
        ax.set_ylabel("average annualised growth, per cent", fontsize=8, color=MUTED)
    axes[-1, 0].set_xlabel("origin: the quarter end at which the forecast was made", fontsize=8, color=MUTED)
    _legend(figure, axes[0, 0], len(POOLED_MODELS) + 1)
    figure.suptitle(
        f"Cross-country mean of the {LABEL_QUANTILE:.2f} quantile forecasts and of the outcome, at the scored origins",
        fontsize=11,
        color=INK,
    )
    return _save(figure, path)


def write_charts(
    scorecard: pd.DataFrame, forecasts: pd.DataFrame, credit: dict[str, pd.DataFrame], out_dir: Path
) -> list[Path]:
    """Write the three charts into `out_dir` and return their paths, in the order of `CHARTS`.

    `credit` is the output of `credit_measures` and `forecasts` are the main panel's, with outcomes. What is
    missing is left blank.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    credit_path, skill_path, forecast_path = (out_dir / name for name in CHARTS)
    return [
        _credit_chart(credit, credit_path),
        _skill_chart(scorecard, skill_path),
        _forecast_chart(forecasts, forecast_path),
    ]
