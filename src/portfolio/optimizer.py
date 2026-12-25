"""
optimizer.py -- the cost-aware convex program:

    maximize_w  a^T w - (lam/2) w^T Sigma w - c1^T |w - w_prev| - (c2/2) ||w - w_prev||^2
    s.t.        sum(w) == 1, w >= 0, w_i <= w_max (except cash), sum(equity w) <= max_equity

c1 is a ONE-WAY cost: |w - w_prev| already charges each leg, so don't pass the round-trip fee.
"""

import cvxpy as cp
import numpy as np
import pandas as pd


def solve(alpha: pd.Series, sigma: pd.DataFrame, w_prev: pd.Series, c1,
          c2: float = 0.0, lam: float = 1.0, w_max: float = 1.0,
          cash_key: str = "cash", max_equity: float = 1.0) -> pd.Series:
    """
    alpha: expected return of each asset in the current universe, incl. `cash_key`.
    sigma: covariance of the same assets, incl. the zero cash row (risk.add_cash_row_col). Must be
        PSD.
    w_prev: previous weights; may include names that left the universe.
    c1: one-way cost, a scalar or a Series by asset. Always 0 for cash.

    Names in `w_prev` but not in `alpha` are forced to 0, since there is no estimate to justify
    holding them. That sale still counts as turnover.

    Returns long-only weights over both sets of names, summing to 1 with cash.
    """
    exited = [tkr for tkr in w_prev.index if tkr not in alpha.index and tkr != cash_key]
    assets = list(alpha.index) + exited
    n = len(assets)

    alpha_vec = np.concatenate([alpha.to_numpy(dtype=float), np.zeros(len(exited))])
    sigma_full = sigma.reindex(index=assets, columns=assets).fillna(0.0).to_numpy(dtype=float)
    w_prev_vec = w_prev.reindex(assets).fillna(0.0).to_numpy(dtype=float)

    if np.isscalar(c1):
        c1_vec = np.full(n, float(c1))
    else:
        c1_vec = c1.reindex(assets).fillna(0.0).to_numpy(dtype=float)
    cash_pos = assets.index(cash_key)
    c1_vec[cash_pos] = 0.0

    w = cp.Variable(n)
    delta = w - w_prev_vec

    objective = cp.Maximize(
        alpha_vec @ w
        - (lam / 2) * cp.quad_form(w, cp.psd_wrap(sigma_full))
        - c1_vec @ cp.abs(delta)
        - (c2 / 2) * cp.sum_squares(delta)
    )
    constraints = [cp.sum(w) == 1, w >= 0]
    for i, tkr in enumerate(assets):
        if tkr == cash_key:
            continue
        constraints.append(w[i] == 0 if tkr in exited else w[i] <= w_max)
    # contrarian overlay (contrarian.equity_exposure): cap total equity weight,
    # residual forced into cash/CDI. max_equity < 1 -> "sell at the violins".
    if max_equity < 1.0:
        equity_idx = [i for i in range(n) if i != cash_pos]
        constraints.append(cp.sum(w[equity_idx]) <= max_equity)

    problem = cp.Problem(objective, constraints)
    problem.solve(solver=cp.OSQP)  # named, so a cvxpy upgrade can't switch it
    if problem.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"optimizer did not converge: status={problem.status}")

    return pd.Series(w.value, index=assets)
