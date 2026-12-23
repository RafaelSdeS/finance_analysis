"""Vendor-neutral fundamentals algebra shared by every source (CVM, yfinance, SEC tiers)."""

import numpy as np
import pandas as pd

# Full on-disk fundamentals schema (validate.FUND_COLS only lists the required subset).
FUND_FULL_COLS = [
    "ticker", "reference_date", "close_price", "shares_outstanding", "market_cap",
    "pl", "pvp", "ev_ebitda", "ev_ebit", "p_ebitda", "p_ebit", "p_sr", "lpa", "vpa",
    "gross_margin", "net_margin", "ebitda_margin", "ebit_margin", "roe", "roa", "roic",
    "ebit_over_assets", "asset_turnover", "p_assets", "current_ratio", "debt_equity",
    "net_debt_equity", "net_debt_ebitda", "net_debt_ebit", "cagr_revenue_5y", "cagr_earnings_5y",
    "net_income", "equity", "net_revenue", "total_debt", "ebitda", "ebit", "net_debt",
    "cash", "total_assets", "current_assets", "current_liabilities",
]


def compute_ratios(r, tax_rate: float = 0.0) -> dict:
    """Ratios from raw line items in full currency units (never thousands).

    `r`: one quarter as a dict -> dict of floats, or a DataFrame of quarters -> dict of
    Series. Missing inputs give NaN and so does a zero denominator (pre-revenue quarters),
    never inf. `tax_rate` turns EBIT into NOPAT for ROIC; the default leaves ROIC pre-tax,
    which is what the US tiers store.
    """
    if isinstance(r, pd.DataFrame):
        def g(key):
            return r[key].astype(float) if key in r.columns else pd.Series(np.nan, index=r.index)
    else:
        # np.float64 (not plain float) so x/0 -> inf/nan instead of ZeroDivisionError.
        def g(key):
            return np.float64(r.get(key, np.nan))
    net_income, equity, net_revenue = g("net_income"), g("equity"), g("net_revenue")
    total_assets, total_debt, ebitda, ebit = g("total_assets"), g("total_debt"), g("ebitda"), g("ebit")
    cash, current_assets, current_liabilities = g("cash"), g("current_assets"), g("current_liabilities")
    shares, close_price = g("shares_outstanding"), g("close_price")
    cost_of_revenue = g("cost_of_revenue")

    market_cap = close_price * shares
    net_debt = total_debt - cash
    ev = market_cap + net_debt

    with np.errstate(divide="ignore", invalid="ignore"):
        out = {
            "market_cap": market_cap,
            "lpa": net_income / shares,
            "vpa": equity / shares,
            "pl": market_cap / net_income,
            "pvp": market_cap / equity,
            "roe": net_income / equity * 100,
            "roa": net_income / total_assets * 100,
            "net_margin": net_income / net_revenue * 100,
            "ebitda_margin": ebitda / net_revenue * 100,
            "net_debt": net_debt,
            "debt_equity": total_debt / equity,
            "ev_ebitda": ev / ebitda,
            "ev_ebit": ev / ebit,
            "p_ebitda": market_cap / ebitda,
            "p_ebit": market_cap / ebit,
            "p_sr": market_cap / net_revenue,
            "ebit_margin": ebit / net_revenue * 100,
            "ebit_over_assets": ebit / total_assets * 100,
            "asset_turnover": net_revenue / total_assets,
            "p_assets": market_cap / total_assets,
            "current_ratio": current_assets / current_liabilities,
            "net_debt_equity": net_debt / equity,
            "net_debt_ebitda": net_debt / ebitda,
            "net_debt_ebit": net_debt / ebit,
            "roic": ebit * (1 - tax_rate) / (total_debt + equity - cash) * 100,
            "gross_margin": (net_revenue - cost_of_revenue) / net_revenue * 100,
            # filled in Stage 2 (cagr_handler) from the full net_income/net_revenue history
            "cagr_revenue_5y": np.nan,
            "cagr_earnings_5y": np.nan,
        }
    # x/0 lands here as inf; clean at the source so raw parquet never stores it.
    return {k: v.where(~np.isinf(v)) if isinstance(v, pd.Series) else (np.nan if np.isinf(v) else v)
            for k, v in out.items()}
