"""
Test P3: company_siblings() groups share classes of the same company by cvm_code.

Pure code, synthetic data — fast group.
"""


import pandas as pd

from src.build_dataset.loaders import company_siblings


def test_company_siblings():
    df = pd.DataFrame({
        "ticker": ["PETR4", "PETR3", "VALE3", "GHOST", "BLANK"],
        "cvm_code": ["9512", "9512", "4170", None, ""],
    })
    got = company_siblings(df)
    assert got["9512"] == ["PETR3", "PETR4"], got
    assert got["4170"] == ["VALE3"], got
    assert None not in got and "" not in got, "null/blank cvm_code must be excluded"
    assert len(got) == 2, got
