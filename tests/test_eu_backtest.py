import numpy as np
import pandas as pd
import pytest
from arch.univariate.base import ARCHModel
from eu_synthetic import GDP_LAG, START, make_cache, make_registry
from statsmodels.regression.quantile_regression import QuantReg

from tail_scorecard.eu_growth import backtest
from tail_scorecard.eu_growth.backtest import attach_outcomes, run_backtest
from tail_scorecard.eu_growth.features import CREDIT_CHANGE_QUARTERS
from tail_scorecard.eu_growth.models import MODELS
from tail_scorecard.realtime import latest
from tail_scorecard.sources import OPEN_END

T = pd.Timestamp
COLUMNS = [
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
QUANTILES = (0.10, 0.25, 0.50)
PANEL_MODELS = list(MODELS)
ALL_MODELS = [*PANEL_MODELS, "garch"]
COUNTRIES = [f"c{i:02d}" for i in range(1, 13)]
MAIN = COUNTRIES[:10]
AFTER_EVERYTHING = T("2030-01-01")
LAGGED_GDP = "c04"  # its GDP has no archive: one vintage, dated after the sample
LAGGED_CREDIT = "c02"  # so has its bank credit
LATE = "c03"  # in the caches where a country joins late, this one, by one quarter


def quarter(index: int) -> pd.Timestamp:
    return (START.to_period("Q") + index).to_timestamp()


def quarter_end(first: pd.Timestamp, quarters_later: int = 0) -> pd.Timestamp:
    return (first.to_period("Q") + quarters_later).end_time.normalize()


# A country's first training row is the first quarter with an 8-quarter credit change. It has 60 rows for
# horizon 4 once GDP is known for the quarter 4 after the 60th.
FIRST_ROW = quarter(CREDIT_CHANGE_QUARTERS)
FIRST_BASE = quarter(CREDIT_CHANGE_QUARTERS + 60 - 1 + 4)
FIRST_RELEASE = (FIRST_BASE.to_period("M") + GDP_LAG).to_timestamp() + pd.DateOffset(days=14)
FIRST_ORIGIN = quarter_end(FIRST_RELEASE)
FIRST_ORIGIN_12 = quarter_end(FIRST_ORIGIN, 8)
LAST = quarter_end(FIRST_ORIGIN, 9)


def single_vintage(frame: pd.DataFrame) -> pd.DataFrame:
    """The latest values as one vintage dated after everything: a series with no archive."""
    values = latest(frame)
    return pd.DataFrame(
        {
            "obs_date": values.index,
            "value": values.to_numpy(),
            "realtime_start": AFTER_EVERYTHING,
            "realtime_end": OPEN_END,
        }
    )


def without_country(cache, country):
    return {key: frame for key, frame in cache.items() if not key.endswith(f"_{country}")}


def joining_late(cache, country, quarters=1):
    """`cache` with every series of `country` starting `quarters` later."""
    out = dict(cache)
    for key, frame in cache.items():
        if key.endswith(f"_{country}"):
            out[key] = frame[frame["obs_date"] >= quarter(quarters)].reset_index(drop=True)
    return out


def stopping(cache, key, last_quarter):
    """`cache` with the series `key` ending with its observations of the quarter that starts on `last_quarter`."""
    frame = cache[key]
    after = last_quarter + pd.DateOffset(months=3)
    return {**cache, key: frame[frame["obs_date"] < after].reset_index(drop=True)}


def corrupt_everything_not_known_at(cache, registry, origin, seed=1):
    """`cache` with every value that `origin` could not know multiplied by noise: GDP, credit and stress.

    A series with an archive at `origin` has its later vintages changed; a series without one has the
    observations that its publication lag puts after `origin` changed.
    """
    rng = np.random.default_rng(seed)
    lags = registry.set_index("key")["pub_lag_months"]
    out = {}
    for key, frame in cache.items():
        if origin >= frame["realtime_start"].min():
            unknown = frame["realtime_start"] > origin
        else:
            unknown = frame["obs_date"] > (origin.to_period("M") - int(lags[key])).to_timestamp()
        frame = frame.copy()
        frame.loc[unknown, "value"] = frame.loc[unknown, "value"] * np.exp(rng.normal(0, 0.3, int(unknown.sum())))
        out[key] = frame
    return out


def rows_at(forecasts, origin):
    return forecasts[forecasts["origin"] == origin].reset_index(drop=True)


def of(forecasts, **equal):
    """The rows of `forecasts` whose columns have the given values."""
    keep = pd.Series(True, index=forecasts.index)
    for column, value in equal.items():
        keep &= forecasts[column].isin(value) if isinstance(value, list) else forecasts[column] == value
    return forecasts[keep].reset_index(drop=True)


@pytest.fixture(scope="module")
def registry():
    return make_registry()


@pytest.fixture(scope="module")
def cache():
    """The synthetic panel, with one country's GDP and another's bank credit lacking an archive."""
    made = make_cache()
    made[f"gdp_{LAGGED_GDP}"] = single_vintage(made[f"gdp_{LAGGED_GDP}"])
    made[f"bank_{LAGGED_CREDIT}"] = single_vintage(made[f"bank_{LAGGED_CREDIT}"])
    return made


@pytest.fixture(scope="module")
def run(cache, registry):
    """All twelve countries, every origin up to LAST."""
    return run_backtest(cache, registry, panel="all", last_origin=LAST)


@pytest.fixture(scope="module")
def late_run(cache, registry):
    """All twelve countries, one of them joining a quarter late, the first three origins."""
    return run_backtest(joining_late(cache, LATE), registry, panel="all", last_origin=quarter_end(FIRST_ORIGIN, 2))


def test_forecast_table_has_every_combination(run):
    forecasts, notes = run
    assert list(forecasts.columns) == COLUMNS
    assert list(notes.columns) == ["country", "note"]
    assert notes.empty
    assert sorted(forecasts["origin"].unique()) == [quarter_end(FIRST_ORIGIN, i) for i in range(10)]
    for (_origin, _horizon), rows in forecasts.groupby(["origin", "horizon"]):
        combos = set(zip(rows["country"], rows["model"], rows["quantile"], strict=True))
        assert len(rows) == 12 * 6 * 3
        assert combos == {(c, m, q) for c in COUNTRIES for m in ALL_MODELS for q in QUANTILES}
    assert forecasts["forecast"].notna().all()
    assert forecasts["reordered"].dtype == bool
    assert forecasts["n_rows"].dtype == np.int64
    ahead = forecasts["outcome_quarter"].dt.to_period("Q").astype("int64") - forecasts["base_quarter"].dt.to_period(
        "Q"
    ).astype("int64")
    assert (ahead == forecasts["horizon"]).all()
    # every country's GDP comes out on the same day, so at an origin all share the last quarter known
    behind = forecasts["origin"].dt.to_period("Q").astype("int64") - forecasts["base_quarter"].dt.to_period("Q").astype(
        "int64"
    )
    assert (behind == 1).all()


def test_stored_forecasts_do_not_cross(run):
    forecasts, _ = run
    wide = forecasts.pivot_table(index=["country", "origin", "horizon", "model"], columns="quantile", values="forecast")
    assert (wide[0.10] <= wide[0.25]).all() and (wide[0.25] <= wide[0.50]).all()


def test_first_origin_waits_for_ten_countries_with_sixty_rows(cache, registry, run, monkeypatch):
    forecasts, _ = run
    assert forecasts.groupby("horizon")["origin"].min().to_dict() == {4: FIRST_ORIGIN, 12: FIRST_ORIGIN_12}
    assert (rows_at(forecasts, FIRST_ORIGIN)["base_quarter"] == FIRST_BASE).all()

    too_early, _ = run_backtest(cache, registry, last_origin=quarter_end(FIRST_ORIGIN, -1))
    assert too_early.empty and list(too_early.columns) == COLUMNS

    fitted = []
    fit = QuantReg.fit

    def recording(self, q=0.5, **kwargs):
        fitted.append(len(self.endog))
        return fit(self, q=q, **kwargs)

    monkeypatch.setattr(QuantReg, "fit", recording)
    main, notes = run_backtest(cache, registry, last_origin=FIRST_ORIGIN)  # the main panel: exactly ten countries
    assert notes.empty
    assert sorted(main["country"].unique()) == MAIN
    assert set(main["origin"]) == {FIRST_ORIGIN} and set(main["horizon"]) == {4}
    assert len(main) == 10 * 6 * 3
    assert set(of(main, model=PANEL_MODELS)["n_rows"]) == {600}
    assert set(fitted) == {600}  # every regression is fitted on the same rows, and they are the rows counted

    # nine countries with sixty rows are not enough, however long they have had them
    nine, notes = run_backtest(joining_late(cache, LATE, 40), registry, last_origin=quarter_end(FIRST_ORIGIN, 3))
    assert nine.empty and notes.empty


def test_a_horizon_that_has_started_goes_on_with_fewer_than_ten_countries(cache, registry, monkeypatch):
    """The ten countries decide the first origin only: once a horizon has started, every later origin is one."""
    gone = "c01"
    same_rows = backtest.same_rows

    def losing_one_after_the_first_origin(training, min_rows):
        panel = same_rows(training, min_rows)
        # at the first origin the last training row of horizon 4 is the one 4 quarters before FIRST_BASE
        if not panel.empty and panel.index.max() > FIRST_BASE - pd.DateOffset(months=12):
            return panel[panel["country"] != gone]
        return panel

    monkeypatch.setattr(backtest, "same_rows", losing_one_after_the_first_origin)
    second = quarter_end(FIRST_ORIGIN, 1)
    forecasts, _ = run_backtest(cache, registry, last_origin=second)  # the main panel: exactly ten countries
    assert sorted(rows_at(forecasts, FIRST_ORIGIN)["country"].unique()) == MAIN
    assert sorted(rows_at(forecasts, second)["country"].unique()) == [country for country in MAIN if country != gone]
    assert set(forecasts["horizon"]) == {4}


def test_a_late_country_has_no_forecast_before_sixty_rows_and_breaks_nothing(run, late_run):
    forecasts, notes = late_run
    joins = quarter_end(FIRST_ORIGIN, 1)
    assert notes.empty  # it is in the cache: it is not dropped, it has no rows yet
    assert sorted(forecasts["origin"].unique()) == [quarter_end(FIRST_ORIGIN, i) for i in range(3)]
    assert of(forecasts, country=LATE)["origin"].min() == joins
    assert LATE not in set(rows_at(forecasts, FIRST_ORIGIN)["country"])
    assert len(rows_at(forecasts, FIRST_ORIGIN)) == 11 * 6 * 3
    assert len(rows_at(forecasts, joins)) == 12 * 6 * 3
    assert forecasts["forecast"].notna().all()

    pooled = of(forecasts, model=PANEL_MODELS)
    assert set(rows_at(pooled, FIRST_ORIGIN)["n_rows"]) == {11 * 60}
    assert set(rows_at(pooled, joins)["n_rows"]) == {11 * 61 + 60}

    # the other countries' forecasts that do not come from the pooled fit are those of the full panel
    others = [country for country in COUNTRIES if country != LATE]
    own = ["unconditional", "garch"]
    before = of(run[0], country=others, model=own, origin=sorted(forecasts["origin"].unique()))
    pd.testing.assert_frame_equal(
        of(forecasts, country=others, model=own).drop(columns="n_rows"), before.drop(columns="n_rows")
    )
    assert (of(forecasts, country=others, model="garch")["n_rows"] == of(before, model="garch")["n_rows"]).all()


@pytest.mark.parametrize("role", ["stress", "bank", "total"])
def test_a_country_whose_input_stopped_has_no_forecast_once_it_cannot_be_carried(cache, registry, run, role):
    """A series that stopped is carried two quarters; after that the country has no rows, not a partial set."""
    stopped = "c01"
    # the first origin forecasts from FIRST_BASE, two quarters after the last one the series has
    cut = stopping(cache, f"{role}_{stopped}", FIRST_BASE - pd.DateOffset(months=6))
    second = quarter_end(FIRST_ORIGIN, 1)
    forecasts, notes = run_backtest(cut, registry, panel="all", last_origin=second)
    assert notes.empty  # it is in the cache: it is not dropped, it has no rows at that origin
    assert forecasts["forecast"].notna().all()

    first = rows_at(forecasts, FIRST_ORIGIN)
    assert sorted(first["country"].unique()) == COUNTRIES and len(first) == 12 * 6 * 3
    later = rows_at(forecasts, second)
    assert sorted(later["country"].unique()) == [country for country in COUNTRIES if country != stopped]
    assert len(later) == 11 * 6 * 3
    assert (later.groupby("country")["model"].nunique() == 6).all()

    # its past rows stay in the pooled panel, and the others' own forecasts are those of the full panel
    assert set(of(later, model=PANEL_MODELS)["n_rows"]) == {12 * 61}
    own = ["unconditional", "garch"]
    others = [country for country in COUNTRIES if country != stopped]
    before = of(run[0], country=others, model=own, origin=second)
    pd.testing.assert_frame_equal(of(later, model=own), before)


def test_a_series_that_stopped_long_ago_leaves_every_model_the_same_countries(cache, registry):
    """With 60 past rows but no bank credit at its base quarter, a country is in no model's forecasts."""
    stopped = "c01"
    cut = stopping(cache, f"bank_{stopped}", FIRST_BASE - pd.DateOffset(months=12))
    last = quarter_end(FIRST_ORIGIN, 3)
    forecasts, notes = run_backtest(cut, registry, last_origin=last)
    assert notes.empty
    assert set(forecasts["origin"]) == {quarter_end(FIRST_ORIGIN, later) for later in range(4)}
    assert forecasts["forecast"].notna().all()
    assert stopped not in set(forecasts["country"])
    others = [country for country in MAIN if country != stopped]
    forecast_for = forecasts.groupby(["origin", "horizon", "model"])["country"].agg(lambda names: sorted(set(names)))
    assert len(forecast_for) == 4 * len(ALL_MODELS) and (forecast_for.map(lambda names: names == others)).all()
    # its 60 rows from before the series stopped are still in the panel the models are fitted on
    assert of(forecasts, model=PANEL_MODELS, origin=FIRST_ORIGIN)["n_rows"].unique().tolist() == [10 * 60]


def test_no_forecasts_at_an_origin_where_no_country_has_every_input(cache, registry):
    cut = cache
    for country in COUNTRIES:
        cut = stopping(cut, f"stress_{country}", FIRST_BASE - pd.DateOffset(months=6))
    forecasts, notes = run_backtest(cut, registry, panel="all", last_origin=quarter_end(FIRST_ORIGIN, 1))
    assert notes.empty
    assert set(forecasts["origin"]) == {FIRST_ORIGIN}
    assert len(forecasts) == 12 * 6 * 3


def test_a_late_country_delays_the_first_origin_when_it_is_the_tenth(cache, registry):
    late = joining_late(cache, LATE)
    waiting, notes = run_backtest(late, registry, last_origin=FIRST_ORIGIN)
    assert waiting.empty and notes.empty
    forecasts, _ = run_backtest(late, registry, last_origin=quarter_end(FIRST_ORIGIN, 1))
    assert set(forecasts["origin"]) == {quarter_end(FIRST_ORIGIN, 1)}
    assert sorted(forecasts["country"].unique()) == MAIN
    assert set(of(forecasts, model=PANEL_MODELS)["n_rows"]) == {9 * 61 + 60}


def test_models_share_n_rows_at_every_origin(run):
    f, _ = run
    qr = f[f["model"].isin(["own_history", "stress", "bank_credit", "total_credit", "unconditional"])]
    assert (qr.groupby(["origin", "horizon"])["n_rows"].nunique() == 1).all()
    # one more row per country and origin
    per_origin = qr[qr["horizon"] == 4].groupby("origin")["n_rows"].first()
    assert list(per_origin) == [12 * (60 + i) for i in range(10)]
    assert of(qr, horizon=12)["n_rows"].min() == 12 * 60


def test_garch_counts_the_growth_history_from_the_first_training_quarter(run):
    garch = of(run[0], model="garch")
    since_first_row = garch["base_quarter"].dt.to_period("Q").astype("int64") - FIRST_ROW.to_period("Q").ordinal + 1
    assert (garch["n_rows"] == since_first_row).all()
    assert garch["n_rows"].min() == 64  # more than the pooled rows per country: growth is known up to the base


def test_nothing_first_knowable_after_an_origin_reaches_its_forecasts(cache, registry, run):
    clean, _ = run
    for origin in [quarter_end(FIRST_ORIGIN, i) for i in (0, 2, 4, 6, 8, 9)]:
        dirty = corrupt_everything_not_known_at(cache, registry, origin)
        for role in ("gdp", "bank", "total", "stress"):  # each of them is corrupted, with or without an archive
            for country in ("c01", LAGGED_GDP, LAGGED_CREDIT):
                assert not dirty[f"{role}_{country}"].equals(cache[f"{role}_{country}"])
        again, _ = run_backtest(dirty, registry, panel="all", last_origin=origin)
        assert len(rows_at(again, origin)) >= 12 * 6 * 3
        pd.testing.assert_frame_equal(rows_at(again, origin), rows_at(clean, origin))


@pytest.mark.parametrize("role", ["gdp", "bank", "total", "stress"])
def test_what_was_known_at_the_origin_does_matter(cache, registry, run, role):
    """The look-ahead test has teeth: corrupting what the origin before could not know changes the forecasts."""
    dirty = corrupt_everything_not_known_at(cache, registry, quarter_end(FIRST_ORIGIN, -1))
    one_role = {key: dirty[key] if key.startswith(f"{role}_") else frame for key, frame in cache.items()}
    again, _ = run_backtest(one_role, registry, panel="all", last_origin=FIRST_ORIGIN)
    before = rows_at(run[0], FIRST_ORIGIN)
    assert len(again) == len(before)
    changed = ~np.isclose(again["forecast"], before["forecast"])
    assert changed.any()
    uses = {"gdp": ALL_MODELS, "stress": ["stress", "bank_credit", "total_credit"], "bank": ["bank_credit"]}
    assert set(again.loc[changed, "model"]) == set(uses.get(role, ["total_credit"]))


def test_modes_say_which_series_were_read_from_vintages(run):
    forecasts, _ = run
    gdp = forecasts.groupby("country")["gdp_mode"].agg(lambda m: "/".join(sorted(set(m)))).to_dict()
    credit = forecasts.groupby("country")["credit_mode"].agg(lambda m: "/".join(sorted(set(m)))).to_dict()
    assert gdp == {country: "lagged" if country == LAGGED_GDP else "vintage" for country in COUNTRIES}
    assert credit == {country: "lagged" if country == LAGGED_CREDIT else "vintage" for country in COUNTRIES}


def test_a_garch_failure_in_the_middle_does_not_stop_the_backtest(cache, registry, run, monkeypatch):
    calls = []
    fit = ARCHModel.fit

    def fails_from_the_seventh(self, **kwargs):
        calls.append(1)
        if len(calls) < 7:
            return fit(self, **kwargs)
        if len(calls) % 2:
            raise np.linalg.LinAlgError("singular matrix")
        result = fit(self, **kwargs)
        result.optimization_result.status = 9  # not converged
        return result

    monkeypatch.setattr(ARCHModel, "fit", fails_from_the_seventh)
    last = quarter_end(FIRST_ORIGIN, 1)
    forecasts, notes = run_backtest(cache, registry, panel="all", last_origin=last)
    assert len(calls) == 24 and notes.empty
    clean = run[0][run[0]["origin"] <= last].reset_index(drop=True)
    assert len(forecasts) == len(clean) == 2 * 12 * 6 * 3

    garch = forecasts["model"] == "garch"
    fitted = garch & (forecasts["origin"] == FIRST_ORIGIN) & forecasts["country"].isin(COUNTRIES[:6])
    assert forecasts.loc[garch & ~fitted, "forecast"].isna().all()
    assert not forecasts.loc[garch, "reordered"].any()
    pd.testing.assert_frame_equal(forecasts[~garch | fitted], clean[~garch | fitted])


def test_crossing_forecasts_are_stored_reordered_and_flagged(cache, registry, monkeypatch):
    fit = QuantReg.fit

    def falling(self, q=0.5, **kwargs):
        result = fit(self, q=q, **kwargs)
        result.params[:] = 0.0
        result.params[:10] = -q  # the ten country effects; the slopes are zero
        return result

    monkeypatch.setattr(QuantReg, "fit", falling)
    forecasts, _ = run_backtest(cache, registry, last_origin=FIRST_ORIGIN)
    regressions = forecasts["model"].isin(["own_history", "stress", "bank_credit", "total_credit"])
    assert forecasts.loc[regressions, "reordered"].all()
    assert not forecasts.loc[~regressions, "reordered"].any()
    wide = forecasts.pivot_table(index=["country", "model"], columns="quantile", values="forecast")
    assert (wide[0.10] <= wide[0.25]).all() and (wide[0.25] <= wide[0.50]).all()
    crossed = wide.loc[(slice(None), ["own_history", "stress", "bank_credit", "total_credit"]), :]
    assert (crossed[0.10] == -0.5).all() and (crossed[0.25] == -0.25).all() and (crossed[0.50] == -0.1).all()


def test_a_regression_that_cannot_be_fitted_keeps_its_rows(cache, registry, monkeypatch):
    def raises(self, q=0.5, **kwargs):
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(QuantReg, "fit", raises)
    forecasts, _ = run_backtest(cache, registry, last_origin=FIRST_ORIGIN)
    assert len(forecasts) == 10 * 6 * 3
    regressions = forecasts["model"].isin(["own_history", "stress", "bank_credit", "total_credit"])
    assert forecasts.loc[regressions, "forecast"].isna().all()
    assert not forecasts.loc[regressions, "reordered"].any()
    assert forecasts.loc[~regressions, "forecast"].notna().all()


def test_a_country_missing_from_the_cache_is_dropped_with_a_note(cache, registry):
    without = without_country(cache, "c05")
    del without["total_c07"]
    forecasts, notes = run_backtest(without, registry, panel="all", last_origin=FIRST_ORIGIN)
    assert list(notes["country"]) == ["c05", "c07"]
    assert notes["note"].str.contains("cache").all()
    assert "total_c07" in notes["note"].iloc[1] and "gdp_c07" not in notes["note"].iloc[1]
    assert sorted(forecasts["country"].unique()) == [c for c in COUNTRIES if c not in ("c05", "c07")]
    assert forecasts["forecast"].notna().all()

    # in the main panel that leaves eight: no forecasts, and still no crash
    forecasts, notes = run_backtest(without, registry, last_origin=FIRST_ORIGIN)
    assert forecasts.empty and list(forecasts.columns) == COLUMNS
    assert list(notes["country"]) == ["c05", "c07"]


def test_an_empty_cache_gives_notes_and_no_forecasts(registry):
    forecasts, notes = run_backtest({}, registry, last_origin=LAST)
    assert forecasts.empty and list(forecasts.columns) == COLUMNS
    assert list(notes["country"]) == MAIN


def test_the_panel_is_main_or_all(cache, registry):
    with pytest.raises(ValueError, match="panel"):
        run_backtest(cache, registry, panel="extra", last_origin=FIRST_ORIGIN)


def test_origins_are_quarter_ends_up_to_the_last_the_gdp_archive_covers(cache):
    gdp = [cache["gdp_c01"], cache["gdp_c02"]]
    newest = max(frame["realtime_start"].max() for frame in gdp)
    origins = backtest._origins(gdp, None)
    assert (origins == origins + pd.offsets.QuarterEnd(0)).all()
    assert origins[-1] <= newest < origins[-1] + pd.offsets.QuarterEnd(1)
    assert origins[0] < FIRST_ORIGIN
    bounded = backtest._origins(gdp, LAST)
    assert bounded[-1] == LAST and bounded[0] == origins[0]
    assert backtest._origins(gdp, LAST - pd.DateOffset(days=1))[-1] == quarter_end(LAST, -1)


def test_outcomes_are_average_annualised_growth_in_the_latest_vintage(cache, registry, run):
    forecasts = rows_at(run[0], FIRST_ORIGIN)
    scored = attach_outcomes(forecasts, cache, registry)
    assert list(scored.columns) == [*COLUMNS, "outcome"]
    pd.testing.assert_frame_equal(scored[COLUMNS], forecasts)
    assert scored["outcome"].notna().all()
    for country in ("c01", LAGGED_GDP):
        final = latest(cache[f"gdp_{country}"])
        for horizon in (4, 12):
            rows = of(scored, country=country, horizon=horizon)
            expected = (400 / horizon) * np.log(final[quarter(71 + horizon)] / final[FIRST_BASE])
            assert np.allclose(rows["outcome"], expected)
    # the first release of the base quarter is not what the outcome is measured from
    first_release = cache["gdp_c01"].sort_values("realtime_start").drop_duplicates("obs_date").set_index("obs_date")
    assert first_release.loc[FIRST_BASE, "value"] != latest(cache["gdp_c01"])[FIRST_BASE]


def test_an_outcome_not_yet_published_is_missing(cache, registry):
    last_quarter = latest(cache["gdp_c01"]).index[-1]
    forecasts = pd.DataFrame(
        {
            "country": ["c01", "c01"],
            "horizon": [4, 4],
            "base_quarter": [last_quarter - pd.DateOffset(months=12), last_quarter - pd.DateOffset(months=9)],
            "outcome_quarter": [last_quarter, last_quarter + pd.DateOffset(months=3)],
        }
    )
    scored = attach_outcomes(forecasts, cache, registry)
    assert np.isfinite(scored["outcome"].iloc[0]) and np.isnan(scored["outcome"].iloc[1])


def from_the_oecd(cache, registry, fetched):
    """The panel with every country's GDP from the OECD: the latest values, one vintage dated the day fetched."""
    gdp = registry["role"] == "gdp"
    one_vintage = {key: single_vintage(cache[key]).assign(realtime_start=fetched) for key in registry.loc[gdp, "key"]}
    return {**cache, **one_vintage}, registry.assign(source=registry["source"].mask(gdp, "oecd"))


@pytest.mark.parametrize("days_before_the_last_origin", [0, 100])
def test_gdp_from_the_oecd_is_read_with_its_lag_at_every_origin(cache, registry, days_before_the_last_origin):
    """The OECD has no archive. An origin on or after the day of the fetch does not read GDP as a vintage."""
    last = quarter_end(FIRST_ORIGIN, 2)
    fetched = last - pd.DateOffset(days=days_before_the_last_origin)
    fetched_later, oecd = from_the_oecd(cache, registry, AFTER_EVERYTHING)
    expected, _ = run_backtest(fetched_later, oecd, last_origin=last)
    forecasts, notes = run_backtest(from_the_oecd(cache, registry, fetched)[0], oecd, last_origin=last)
    assert notes.empty and set(forecasts["origin"]) == {quarter_end(FIRST_ORIGIN, i) for i in range(3)}
    assert set(forecasts["gdp_mode"]) == {"lagged"}
    assert set(of(forecasts, country="c01")["credit_mode"]) == {"vintage"}
    behind = forecasts["origin"].dt.to_period("Q").astype("int64") - forecasts["base_quarter"].dt.to_period("Q").astype(
        "int64"
    )
    assert (behind == 1).all()  # four months before the last month of a quarter is in the quarter before
    pd.testing.assert_frame_equal(forecasts, expected)


@pytest.mark.parametrize(
    ("role", "source", "gdp_mode", "credit_mode"),
    [
        ("gdp", "fred", "vintage", "vintage"),
        ("gdp", "oecd", "lagged", "vintage"),
        ("gdp", "ecb", "lagged", "vintage"),
        ("bank", "ecb", "vintage", "lagged"),
        ("total", "oecd", "vintage", "lagged"),
    ],
)
def test_the_source_and_not_the_role_decides_how_a_series_is_read(cache, registry, role, source, gdp_mode, credit_mode):
    keys = {name: f"{name}_c01" for name in backtest.ROLES}
    series = registry.set_index("key")
    series.loc[keys[role], "source"] = source
    inputs = backtest._country_inputs(keys, cache, series, FIRST_ORIGIN)
    assert (inputs.gdp_mode, inputs.credit_mode) == (gdp_mode, credit_mode)


def test_the_last_origin_of_gdp_with_one_vintage_is_the_last_quarter_end_by_the_day_it_was_fetched(cache):
    def last_origin(fetched):
        return backtest._origins([single_vintage(cache["gdp_c01"]).assign(realtime_start=T(fetched))], None)[-1]

    assert last_origin("2026-12-30") == T("2026-09-30")
    assert last_origin("2026-12-31") == T("2026-12-31")
    assert last_origin("2027-01-01") == T("2026-12-31")


def test_stress_is_read_with_its_publication_lag_even_at_an_origin_its_one_vintage_covers(cache, registry):
    """The stress index has no archive. Fetched on or before an origin, it is still not read as a vintage."""
    keys = {role: f"{role}_c01" for role in backtest.ROLES}
    series = registry.set_index("key")
    series.loc[keys["stress"], "pub_lag_months"] = (
        6  # so that the lag, not GDP, decides the last quarter of stress that is known
    )
    fetched_on_the_origin = dict(cache)
    fetched_on_the_origin[keys["stress"]] = cache[keys["stress"]].assign(realtime_start=FIRST_ORIGIN)
    later = backtest._country_inputs(keys, cache, series, FIRST_ORIGIN)
    earlier = backtest._country_inputs(keys, fetched_on_the_origin, series, FIRST_ORIGIN)
    pd.testing.assert_frame_equal(earlier.feats, later.feats)
    # the quarter of the base is past the lag: its stress is the value carried from the quarter before
    stress = earlier.feats["stress"]
    assert stress.loc[earlier.base_quarter] == stress.loc[earlier.base_quarter - pd.DateOffset(months=3)]
