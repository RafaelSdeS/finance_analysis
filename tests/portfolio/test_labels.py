"""
test_labels.py -- synthetic checks for forward_excess_return (proposal
§2.2): hand-computed expected values, so the vectorized shift/cumsum
implementation is checked against independent arithmetic, not itself.

Fast group (synthetic only).
"""


import numpy as np
import pandas as pd

from src.portfolio.labels import forward_excess_return

H = 3


def _panel():
    dates = pd.bdate_range("2020-01-01", periods=10)
    adj_close = [100.0 + i for i in range(10)]  # +1/day
    cdi = [0.01] * 10  # constant 0.01%/day
    degraded = [0] * 10
    degraded[2] = 1  # flag one row to check masking
    df = pd.DataFrame({
        "ticker": "AAA", "trade_date": dates, "adj_close": adj_close,
        "cdi": cdi, "adj_close_precision_degraded": degraded,
    })
    return df


def test_labels():

    df = _panel()
    label = forward_excess_return(df, horizon_td=H)["label"]

    # Hand-computed expected values, independent of the implementation's own
    # shift/cumsum machinery.
    adj = df["adj_close"].to_numpy()
    cdi_gross = 1 + df["cdi"].to_numpy() / 100
    for i in range(len(df) - H):
        expected_fwd_ret = adj[i + H] / adj[i] - 1
        expected_fwd_cdi = np.prod(cdi_gross[i + 1: i + 1 + H]) - 1
        expected = expected_fwd_ret - expected_fwd_cdi
        if i == 2:  # masked by adj_close_precision_degraded
            ok = pd.isna(label.iloc[i])
            assert ok, f"row {i} masked (precision_degraded=1)"
        else:
            ok = np.isclose(label.iloc[i], expected, atol=1e-10)
            assert ok, (
                f"row {i} matches hand-computed label"
                f" -- got {label.iloc[i]:.8f}, expected {expected:.8f}")

    trailing_ok = label.iloc[-H:].isna().all()
    assert trailing_ok, f"last {H} rows are NaN (no forward window, never imputed)"

    # Row order independence: shuffle the input, confirm output realigns correctly.
    shuffled = df.sample(frac=1, random_state=0)
    shuffled_label = forward_excess_return(shuffled, horizon_td=H)["label"]
    realign_ok = np.allclose(
        shuffled_label.reindex(df.index).to_numpy(dtype=float),
        label.to_numpy(dtype=float), equal_nan=True,
    )
    assert realign_ok, "output aligns to input index regardless of input row order"

    # Non-positive adj_close at the base row must not divide-by-zero into a
    # bogus finite label -- it should come back NaN.
    df2 = _panel()
    df2.loc[0, "adj_close"] = 0.0
    label2 = forward_excess_return(df2, horizon_td=H)["label"]
    nonpositive_ok = pd.isna(label2.iloc[0])
    assert nonpositive_ok, "non-positive adj_close at the base row -> NaN label"


def test_label_close_is_the_date_the_label_became_known():
    df = _panel()
    out = forward_excess_return(df, horizon_td=H)
    assert out["label_close"].iloc[0] == df["trade_date"].iloc[H]
    assert out["label_close"].isna().equals(out["label"].isna())

    # a halt of 100 days inside the window: known only when the H-th row really traded
    halted = df.copy()
    halted.loc[2:, "trade_date"] += pd.Timedelta(days=100)
    assert forward_excess_return(halted, horizon_td=H)["label_close"].iloc[1] == halted["trade_date"].iloc[1 + H]
