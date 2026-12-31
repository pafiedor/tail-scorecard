"""The walk-forward backtest of the country panel: at each quarter end, forecast from what was known on that day.

At every origin each series of each country is taken as it was known then (`realtime.known_at`; a series whose
source has no archive always as the latest values with its publication lag, `realtime.lagged`), and the
features and the training rows are rebuilt from those series alone. For each horizon the countries' training
rows are stacked into the same-rows panel (`features.same_rows`), and the five panel models are fitted on exactly
that panel; GARCH is fitted on each country's quarterly growth from the first quarter of its rows in the panel.
Each country is forecast from the last quarter of its GDP known at the origin, and only when every feature is
known for that quarter. Outcomes are attached afterwards, from the latest vintage.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tail_scorecard.eu_growth import models
from tail_scorecard.eu_growth.features import FEATURE_COLUMNS, features, same_rows, training_rows
from tail_scorecard.realtime import known_at, lagged, latest
from tail_scorecard.us_costs.models import reorder

HORIZONS = (4, 12)
QUANTILES = (0.10, 0.25, 0.50)
MIN_COUNTRIES = 10  # a horizon's first origin is the first with this many countries in the same-rows panel
MIN_ROWS = 60  # a country with fewer training rows at an origin is not in the panel

ROLES = ("gdp", "bank", "total", "stress")
NO_ARCHIVE = ("ecb", "oecd")  # this application's sources that give only today's values
PANELS = ("main", "all")

FORECAST_COLUMNS = [
    "country",
    "horizon",
    "quantile",
    "model",
    "origin",
    "base_quarter",
    "outcome_quarter",
    "forecast",
    "reordered",
    "gdp_mode",
    "credit_mode",
    "n_rows",
]
NOTE_COLUMNS = ["country", "note"]


@dataclass(frozen=True)
class CountryInputs:
    """What one origin gives the models for one country."""

    base_quarter: pd.Timestamp  # the last quarter of GDP known at the origin
    gdp: pd.Series  # GDP as known at the origin
    feats: pd.DataFrame  # the features, one row per quarter of `gdp`
    gdp_mode: str
    credit_mode: str  # `vintage` only when both credit series were read from their vintages


def kept_countries(
    cache: dict[str, pd.DataFrame], registry: pd.DataFrame, panel: str = "main"
) -> tuple[dict[str, dict[str, str]], list[dict]]:
    """The cache key of each role's series for every country of `panel`, and a note on each country dropped.

    A country is dropped when the registry rows of its four roles are not all in the cache.
    """
    if panel not in PANELS:
        raise ValueError(f"panel is {panel!r}, expected one of {PANELS}")
    rows = registry if panel == "all" else registry[registry["panel"] == "main"]
    kept, notes = {}, []
    for country, group in rows.groupby("country", sort=False):
        keys = dict(zip(group["role"], group["key"], strict=True))
        absent = [keys.get(role, f"a {role} series") for role in ROLES if keys.get(role) not in cache]
        if absent:
            notes.append({"country": country, "note": f"dropped: not in the cache: {', '.join(absent)}"})
        else:
            kept[country] = {role: keys[role] for role in ROLES}
    return kept, notes


def _quarter_end_on_or_before(date: pd.Timestamp) -> pd.Period:
    quarter = pd.Timestamp(date).to_period("Q")
    return quarter if quarter.end_time.normalize() <= pd.Timestamp(date) else quarter - 1


def _origins(gdp: list[pd.DataFrame], last_origin: pd.Timestamp | None) -> pd.DatetimeIndex:
    """Every quarter end at which a country could have `MIN_ROWS` training rows, up to `last_origin`.

    The first is `MIN_ROWS` quarters and the shortest horizon after the earliest observation of GDP: no country
    has enough rows before. Without `last_origin`, the last one is the last quarter end the archives of GDP
    cover: the last on or before their newest vintage date, which without an archive is the day of the fetch.
    """
    first = min(frame["obs_date"].min() for frame in gdp).to_period("Q") + MIN_ROWS - 1 + min(HORIZONS)
    last = max(frame["realtime_start"].max() for frame in gdp) if last_origin is None else last_origin
    quarters = pd.period_range(first, _quarter_end_on_or_before(last), freq="Q")
    return pd.DatetimeIndex(quarters.end_time.normalize())


def _country_inputs(
    keys: dict[str, str], cache: dict[str, pd.DataFrame], series: pd.DataFrame, origin: pd.Timestamp
) -> CountryInputs | None:
    """The inputs of one country at `origin`; None when one of its four series has nothing known yet.

    `series` is the registry by key. It gives each series its publication lag and its source; a series from a
    source with no archive is read with the lag at every origin.
    """
    known, modes = {}, {}
    for role in ROLES:
        frame, lag = cache[keys[role]], int(series.at[keys[role], "pub_lag_months"])
        if series.at[keys[role], "source"] in NO_ARCHIVE:
            # its one vintage is dated the day it was fetched, and it is never read as a vintage
            values, modes[role] = lagged(frame, origin, lag), "lagged"
        else:
            values, modes[role] = known_at(frame, origin, lag)
        known[role] = values.dropna()
        if known[role].empty:
            return None
    both_credit = modes["bank"] == modes["total"] == "vintage"
    return CountryInputs(
        base_quarter=known["gdp"].index[-1],
        gdp=known["gdp"],
        feats=features(known["gdp"], known["stress"], known["bank"], known["total"]),
        gdp_mode=modes["gdp"],
        credit_mode="vintage" if both_credit else "lagged",
    )


def _stored(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """A model's forecasts as they are stored, and whether each country's were reordered.

    A country's forecasts are sorted to be non-decreasing in the quantile; a country with a missing forecast has
    them all missing.
    """
    stored = pd.DataFrame(np.nan, index=table.index, columns=table.columns, dtype=float)
    reordered = pd.Series(False, index=table.index)
    for country, row in table.iterrows():
        if row.notna().all():
            ordered, reordered[country] = reorder(row.to_dict())
            stored.loc[country] = [ordered[q] for q in table.columns]
    return stored, reordered


def _horizon_rows(origin: pd.Timestamp, horizon: int, panel: pd.DataFrame, at: dict[str, CountryInputs]) -> list[dict]:
    """The forecasts of every model for the countries of `panel`, the same rows of this origin and horizon.

    A country of the panel is forecast only when every feature is known for its base quarter: a country with an
    input that stopped, or that is further behind than it may be carried, has no rows, whatever the model. Its
    rows stay in the panel the models are fitted on.
    """
    latest_features = {
        country: at[country].feats.loc[at[country].base_quarter] for country in panel["country"].unique()
    }
    complete = [country for country, row in latest_features.items() if row[FEATURE_COLUMNS].notna().all()]
    if not complete:
        return []
    countries = pd.Index(complete, name="country")
    now = pd.DataFrame([latest_features[country] for country in countries], index=countries)
    first_quarter = {country: panel.index[panel["country"] == country].min() for country in countries}
    growth1 = {country: at[country].feats["growth1"] for country in countries}

    # A panel model returns its forecasts already sorted. Asking for one quantile at a time gives them as
    # fitted (each quantile is its own regression either way), so that a reordering can be recorded.
    tables = {
        name: pd.concat([model(panel, now, (quantile,)) for quantile in QUANTILES], axis=1)
        for name, model in models.MODELS.items()
    }
    n_rows = {name: dict.fromkeys(countries, len(panel)) for name in tables}
    tables["garch"] = models.garch(growth1, first_quarter, horizon, QUANTILES)
    n_rows["garch"] = {c: int(growth1[c].loc[first_quarter[c] :].notna().sum()) for c in countries}

    rows = []
    for name, table in tables.items():
        stored, reordered = _stored(table)
        for country in countries:
            base_quarter = at[country].base_quarter
            for quantile in QUANTILES:
                rows.append(
                    {
                        "country": country,
                        "horizon": horizon,
                        "quantile": quantile,
                        "model": name,
                        "origin": origin,
                        "base_quarter": base_quarter,
                        "outcome_quarter": base_quarter + pd.DateOffset(months=3 * horizon),
                        "forecast": stored.loc[country, quantile],
                        "reordered": bool(reordered[country]),
                        "gdp_mode": at[country].gdp_mode,
                        "credit_mode": at[country].credit_mode,
                        "n_rows": n_rows[name][country],
                    }
                )
    return rows


def run_backtest(
    cache: dict[str, pd.DataFrame],
    registry: pd.DataFrame,
    panel: str = "main",
    last_origin: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The forecasts, one row per origin, horizon, model, country and quantile, and the notes on dropped countries.

    `panel="main"` uses the registry's `main` rows only, `panel="all"` every row. Origins are quarter ends; they
    stop at `last_origin`, or at the last quarter end the archives of GDP cover. A horizon's first origin is the
    first at which `MIN_COUNTRIES` countries each have `MIN_ROWS` rows in the same-rows panel; from then on every
    country in that panel is forecast for which every feature is known at its base quarter. A country that lacks
    an input there, or `MIN_ROWS` rows, has no rows at that origin, for any model. `base_quarter` is the last
    quarter of the country's GDP known at the origin, and the forecast is of average annualised growth from it to
    `outcome_quarter`. `forecast` is the value after reordering; a model that cannot forecast keeps its rows,
    with NaN. `n_rows` is the length of the same-rows panel the five panel
    models were fitted on and, for `garch`, of the growth history it was fitted on. `gdp_mode` and `credit_mode`
    say whether the country's GDP and its two credit series were read from their vintages at that origin
    (`vintage`) or from the latest values with a publication lag (`lagged`); a series whose source has no
    archive (`NO_ARCHIVE`) is always lagged.
    """
    kept, notes = kept_countries(cache, registry, panel)
    rows = []
    if kept:
        series = registry.set_index("key")
        started = set()
        for origin in _origins([cache[keys["gdp"]] for keys in kept.values()], last_origin):
            at = {country: _country_inputs(keys, cache, series, origin) for country, keys in kept.items()}
            at = {country: inputs for country, inputs in at.items() if inputs is not None}
            for horizon in HORIZONS:
                training = {country: training_rows(inputs.gdp, inputs.feats, horizon) for country, inputs in at.items()}
                same = same_rows(training, MIN_ROWS)
                if same["country"].nunique() >= MIN_COUNTRIES:
                    started.add(horizon)
                if horizon in started and not same.empty:
                    rows.extend(_horizon_rows(origin, horizon, same, at))
    return pd.DataFrame(rows, columns=FORECAST_COLUMNS), pd.DataFrame(notes, columns=NOTE_COLUMNS)


def attach_outcomes(forecasts: pd.DataFrame, cache: dict[str, pd.DataFrame], registry: pd.DataFrame) -> pd.DataFrame:
    """`forecasts` with `outcome`: average annualised growth from `base_quarter` to `outcome_quarter`.

    It is measured in the latest vintage of the country's GDP, the series the registry gives that role. NaN
    where either quarter is not published.
    """
    gdp = registry[registry["role"] == "gdp"].set_index("country")["key"]
    out = forecasts.copy()
    out["outcome"] = np.nan
    for country, rows in out.groupby("country"):
        logs = np.log(latest(cache[gdp[country]]))
        change = logs.reindex(rows["outcome_quarter"]).to_numpy() - logs.reindex(rows["base_quarter"]).to_numpy()
        out.loc[rows.index, "outcome"] = (400 / rows["horizon"].to_numpy()) * change
    return out
