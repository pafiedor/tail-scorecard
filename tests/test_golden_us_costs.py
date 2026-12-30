"""The first application's published numbers, reproduced from the local cache.

The cache is not in the repository, so these tests are skipped where it is absent, as in CI. They are never
updated to match new output: a failure means that a published number is no longer reproduced.
"""

from pathlib import Path

import pandas as pd
import pytest

from tail_scorecard.registry import load_registry
from tail_scorecard.scoring import scorecard
from tail_scorecard.sources import load_cache
from tail_scorecard.us_costs.backtest import attach_outcomes, run_backtest
from tail_scorecard.us_costs.same_rows import same_rows_check, same_rows_forecasts

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
TARGET = "ppi_resi_inputs_goods"

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not (DATA / "forecasts.parquet").is_file(), reason="no cache"),
]


def series_cache() -> dict[str, pd.DataFrame]:
    """The cached series alone: the forecasts lie in the same directory and are not one."""
    return {key: frame for key, frame in load_cache(DATA).items() if key != "forecasts"}


def test_scorecard_is_reproduced_to_the_byte(tmp_path):
    scorecard(pd.read_parquet(DATA / "forecasts.parquet")).to_csv(tmp_path / "s.csv", index=False)
    assert (tmp_path / "s.csv").read_bytes() == (RESULTS / "scorecard.csv").read_bytes()


def test_forecasts_are_reproduced_for_one_target():
    cached = pd.read_parquet(DATA / "forecasts.parquet")
    cached = cached[cached["target"] == TARGET].reset_index(drop=True)
    cache = series_cache()
    made, _ = run_backtest(cache, load_registry(), [TARGET], last_origin=cached["origin"].max())
    pd.testing.assert_frame_equal(attach_outcomes(made, cache).reset_index(drop=True), cached, rtol=1e-9)


def test_same_rows_check_is_reproduced_to_the_byte(tmp_path):
    cache = series_cache()
    forecasts = attach_outcomes(same_rows_forecasts(cache, load_registry()), cache)
    check = same_rows_check(forecasts, pd.read_csv(RESULTS / "scorecard.csv"))
    check.to_csv(tmp_path / "c.csv", index=False)
    assert (tmp_path / "c.csv").read_bytes() == (RESULTS / "same_rows_check.csv").read_bytes()
