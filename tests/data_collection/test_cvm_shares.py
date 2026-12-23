import pandas as pd
import pytest

from src.data_collection import config
from src.data_collection.cvm import http, shares


def test_first_filed_count_wins_for_a_restated_date(tmp_path, monkeypatch):
    """The 2024 form restates the 2016 count for a later 3:1 split. ratios.py applies that split
    itself, so keeping the restated count would apply it twice."""
    monkeypatch.setattr(config, "CVM_DIR", tmp_path)
    monkeypatch.setattr(shares, "SHARES_PATH", tmp_path / "shares.parquet")
    monkeypatch.setattr(http, "fetch_zip", lambda *a: None)
    # enough companies for an unstable sort to reorder equal dates
    for year, count in ((2017, 100), (2024, 300)):
        pd.DataFrame({"cnpj": [f"{i:014d}" for i in range(500)], "effective_date": "2016-09-13",
                      "shares": count}).to_parquet(tmp_path / f"fre_{year}.parquet")
    df = shares.collect_shares()
    assert len(df) == 500 and (df["shares"] == 100).all()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
