"""
test_dividend_basis.py -- Yahoo divides past dividends by later splits; we store what was paid.
"""

import pandas as pd

from src.data_collection.yf._common import _extract_dividends


def test_dividends_are_stored_as_paid():
    # BBAS3: 0.41 paid in March 2024, 1:2 split in April. Yahoo reports 0.205.
    days = pd.to_datetime(["2024-03-12", "2024-04-16", "2024-06-12", "2025-01-02"]).tz_localize("America/Sao_Paulo")
    raw = pd.DataFrame({"Dividends": [0.205, 0.10, 0.45, 0.0], "Stock Splits": [0.0, 2.0, 0.0, 10.0]}, index=days)
    out = _extract_dividends("BBAS3", raw)
    # both later splits, only the 1:10 (a split doesn't apply to its own day), only the 1:10
    assert out["value_per_share"].tolist() == [0.205 * 20, 1.0, 4.5]
    assert _extract_dividends("BBAS3", raw.drop(columns="Stock Splits"))["value_per_share"].tolist() == [0.205, 0.10, 0.45]
    assert _extract_dividends("BBAS3", raw.assign(Dividends=0.0)).empty
