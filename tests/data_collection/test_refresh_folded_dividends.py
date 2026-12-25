"""
test_refresh_folded_dividends.py -- which collector refresh.py calls, with what, for each --only
combination. Offline.
"""

from pathlib import Path
from unittest import mock

import pytest

from src.data_collection import refresh

DIVS = Path("dividends")


@pytest.mark.parametrize("stages, full, prices_call, dividends_called", [
    ({"prices", "dividends"}, False, {"tail_only": True, "dividend_dir": DIVS}, False),
    ({"prices"}, False, {"tail_only": True, "dividend_dir": None}, False),
    ({"prices", "dividends"}, True, {"tail_only": False, "dividend_dir": DIVS}, False),
    ({"dividends"}, False, None, True),
    ({"macro"}, False, None, False),
])
def test_stage_combinations(stages, full, prices_call, dividends_called):
    with mock.patch.object(refresh, "collect_prices_yf") as prices, \
         mock.patch.object(refresh, "collect_dividends_yf") as dividends:
        refresh._refresh_prices_and_dividends(["AAPL"], "test", stages, full, workers=1, dividend_dir=DIVS,
                                              price_dir=Path("prices"), suffix="", floor="1900-01-01")
    if prices_call is None:
        prices.assert_not_called()
    else:
        prices.assert_called_once_with(["AAPL"], "test", workers=1, price_dir=Path("prices"), suffix="",
                                       floor="1900-01-01", **prices_call)
    assert dividends.called == dividends_called
    if dividends_called:
        dividends.assert_called_once_with(["AAPL"], "test", dividend_dir=DIVS, workers=1, suffix="",
                                          floor="1900-01-01")
