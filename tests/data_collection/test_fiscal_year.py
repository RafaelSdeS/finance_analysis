"""
test_fiscal_year.py -- quarterly and trailing-12-month flows when the fiscal year doesn't end in
December. Doing this by calendar year got the annual revenue wrong in 77 of 80 cases.
"""

import pandas as pd
import pytest

from src.data_collection import config
from src.data_collection.cvm.ratios import _ttm
from src.data_collection.cvm.statements import load_statements


def _cache(tmp_path, cnpj, itr, dfp):
    """itr/dfp: {date: (quarter or annual revenue, cumulative depreciation)}, as CVM files them."""
    for doc, filings in (("ITR", itr), ("DFP", dfp)):
        rows = [(cnpj, pd.Timestamp(d), col, v, doc)
                for d, pair in filings.items() for col, v in zip(("net_revenue", "depr_amort"), pair)]
        frame = pd.DataFrame(rows, columns=["cnpj", "reference_date", "col", "value", "report_type"])
        frame.to_parquet(tmp_path / f"stmt_{doc.lower()}_{cnpj}.parquet")


@pytest.fixture
def statements(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CVM_DIR", tmp_path)
    # fiscal year ends in March, and the current one has no annual report yet
    _cache(tmp_path, "MARCH",
           {"2022-06-30": (10, 1), "2022-09-30": (20, 3), "2022-12-31": (30, 6), "2023-06-30": (11, 1), "2023-09-30": (21, 4)},
           {"2023-03-31": (100, 10)})
    _cache(tmp_path, "DEC",
           {"2022-03-31": (10, 1), "2022-06-30": (20, 3), "2022-09-30": (30, 6)}, {"2022-12-31": (100, 10)})
    # second quarter never filed
    _cache(tmp_path, "GAP",
           {"2022-03-31": (10, 1), "2022-09-30": (30, 6)}, {"2022-12-31": (100, 10)})
    # January year end, on month ends that no calendar quarter has
    _cache(tmp_path, "JAN",
           {"2022-04-30": (10, 1), "2022-07-31": (20, 3), "2022-10-31": (30, 6)}, {"2023-01-31": (100, 10)})
    return load_statements().set_index(["cnpj", "reference_date"])


def test_quarters(statements):
    for cnpj in ("MARCH", "DEC", "JAN"):
        q = statements.loc[cnpj]
        assert list(q["net_revenue"].iloc[:4]) == [10, 20, 30, 40], cnpj
        assert list(q["depr_amort"].iloc[:4]) == [1, 2, 3, 4], cnpj
    # the open year follows the last known year end
    assert list(statements.loc["MARCH"]["depr_amort"].iloc[4:]) == [1, 3]


def test_missing_quarter_is_nan_not_wrong(statements):
    gap = statements.loc["GAP"]
    assert pd.isna(gap["net_revenue"].iloc[-1])
    assert list(gap["depr_amort"].isna()) == [False, True, False]


def test_ttm_equals_the_annual_report(statements):
    for cnpj in ("MARCH", "DEC", "JAN"):
        ttm = _ttm(statements.loc[cnpj].reset_index(), ["net_revenue", "depr_amort"])
        assert ttm["net_revenue"].iloc[:3].isna().all()
        assert ttm["net_revenue"].iloc[3] == 100 and ttm["depr_amort"].iloc[3] == 10
    # across the year end: Oct-Dec 30 + Jan-Mar 40 + Apr-Jun 11 + Jul-Sep 21
    assert _ttm(statements.loc["MARCH"].reset_index(), ["net_revenue"])["net_revenue"].iloc[-1] == 102
    assert _ttm(statements.loc["GAP"].reset_index(), ["net_revenue"])["net_revenue"].isna().all()
