"""How closely the two credit measures move together, country by country. A check made after the result.

Numbers only: for each country and each of two periods, the correlation of `bank8` with `total8` and the mean
absolute gap between them, over the quarters of the period in which both are there. Nothing here enters a
forecast, a score or a label.
"""

import numpy as np
import pandas as pd

# first and last quarter of each period; None is open
PERIODS = {"1996-2013": ("1996Q1", "2013Q4"), "2014 on": ("2014Q1", None)}
COLUMNS = ["country", "period", "n_quarters", "correlation", "mean_abs_gap"]
MIN_QUARTERS = 3  # fewer give no correlation worth the name


def _correlation(bank: np.ndarray, total: np.ndarray) -> float:
    """The correlation of the two; NaN with fewer than `MIN_QUARTERS` values or when either does not move."""
    if len(bank) < MIN_QUARTERS or np.ptp(bank) == 0 or np.ptp(total) == 0:
        return float("nan")
    return float(np.corrcoef(bank, total)[0, 1])


def credit_comovement(credit: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per country and period, in the order of `credit` and of `PERIODS`.

    `credit` is `report.credit_measures`: by country, `bank8` and `total8` by quarter start. `n_quarters` counts
    the quarters of the period in which both measures are there; `correlation` is theirs over those quarters,
    and `mean_abs_gap` the mean of `|bank8 - total8|`, in points of GDP. NaN where there is nothing to compute.
    """
    rows = []
    for country, measures in credit.items():
        both = measures[["bank8", "total8"]].dropna()
        quarters = pd.PeriodIndex(both.index, freq="Q")
        for period, (first, last) in PERIODS.items():
            inside = quarters >= pd.Period(first, freq="Q")
            if last is not None:
                inside &= quarters <= pd.Period(last, freq="Q")
            bank, total = both.loc[inside, "bank8"].to_numpy(float), both.loc[inside, "total8"].to_numpy(float)
            rows.append(
                {
                    "country": country,
                    "period": period,
                    "n_quarters": len(bank),
                    "correlation": _correlation(bank, total),
                    "mean_abs_gap": float(np.abs(bank - total).mean()) if len(bank) else float("nan"),
                }
            )
    return pd.DataFrame(rows, columns=COLUMNS)
