"""
risk.py -- the risk model: covariance with Ledoit-Wolf shrinkage. The raw sample covariance of
30-500 assets is ill-conditioned, or singular when the window is shorter than the asset count, and
the optimizer would act on its noise.
"""

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


def shrinkage_cov(returns_window: pd.DataFrame) -> pd.DataFrame:
    """Shrunk covariance of daily returns (DataFrame[date, ticker]). Tickers with any NaN in the
    window are dropped."""
    clean = returns_window.dropna(axis=1, how="any")
    if clean.shape[1] == 0 or clean.shape[0] == 0:
        return pd.DataFrame(index=[], columns=[])
    lw = LedoitWolf().fit(clean.to_numpy())
    return pd.DataFrame(lw.covariance_, index=clean.columns, columns=clean.columns)


def add_cash_row_col(sigma: pd.DataFrame, cash_key: str = "cash") -> pd.DataFrame:
    """Append a zero row/column for cash: its return is known, so it carries no risk."""
    sigma = sigma.copy()
    sigma[cash_key] = 0.0
    sigma.loc[cash_key] = 0.0
    return sigma


def condition_number(sigma: pd.DataFrame) -> float:
    """Condition number. Check it before adding the cash row, which makes the matrix singular."""
    return float(np.linalg.cond(sigma.to_numpy()))


def is_psd(sigma: pd.DataFrame, tol: float = 1e-8) -> bool:
    """Positive semi-definite check via eigenvalues (a small negative
    tolerance absorbs floating-point noise around exact-zero eigenvalues)."""
    eigvals = np.linalg.eigvalsh(sigma.to_numpy())
    return bool(np.all(eigvals >= -tol))
