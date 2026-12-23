"""
test_run_alpha_diagnostic.py -- checks for run_alpha_diagnostic.make_alpha_weighted_fn's
no-trade band (plan Phase 1.1): a name already held should survive a rank
dip that a fresh buy wouldn't clear.

Fast group (synthetic only). Run: python tests/portfolio/test_run_alpha_diagnostic.py
"""

import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.portfolio import panel  # noqa: E402
from src.portfolio.backtest import make_alpha_weighted_fn  # noqa: E402
from src.portfolio.panel import window_bounds  # noqa: E402


def test_window_bounds():
    """window_bounds (plan Phase V.0c) against a fabricated split_config.json --
    monkeypatches the module's SPLIT_CONFIG_PATH so this stays fast/synthetic,
    not a dependency on the real (gitignored, locally-built) split file."""
    tmp = Path(tempfile.mkdtemp()) / "split_config.json"
    tmp.write_text(json.dumps({"train_end": "2018-07-30", "val_end": "2022-07-26"}))
    orig_path = panel.SPLIT_CONFIG_PATH
    panel.SPLIT_CONFIG_PATH = tmp
    try:
        full_ok = window_bounds("full") == (None, None)
        assert full_ok, (
            "window='full' returns (None, None) -- unrestricted, today's original behavior"
            f" -- got {window_bounds('full')}")

        train_ok = window_bounds("train") == (pd.Timestamp("2018-07-30"), None)
        assert train_ok, (
            "window='train' truncates input at train_end, doesn't restrict eval"
            f" -- got {window_bounds('train')}")

        trainval_ok = window_bounds("trainval") == (pd.Timestamp("2022-07-26"), None)
        assert trainval_ok, (
            "window='trainval' truncates input at val_end"
            f" -- got {window_bounds('trainval')}")

        test_ok = window_bounds("test") == (None, pd.Timestamp("2022-07-26"))
        assert test_ok, (
            "window='test' does NOT truncate input, only restricts eval to > val_end"
            f" -- got {window_bounds('test')}")

        raised = False
        try:
            window_bounds("bogus")
        except ValueError:
            raised = True
        assert raised, "an unknown window name raises, doesn't silently fall through to full"
    finally:
        panel.SPLIT_CONFIG_PATH = orig_path


def test_run_alpha_diagnostic():

    # 10 tickers ranked T0 (best) .. T9 (worst) by alpha.
    uni = {f"T{i}" for i in range(10)}
    preds = {f"T{i}": 1.0 - i * 0.1 for i in range(10)}

    # top_frac=0.5 -> buy top 5 (T0-T4); hold_frac=0.7 -> once held, stay in top 7 (T0-T6).
    fn = make_alpha_weighted_fn({"d1": preds, "d2": preds}, top_frac=0.5, hold_frac=0.7)

    w1 = fn("d1", uni, {"prev_weights": {}})
    entry_ok = set(w1) == {f"T{i}" for i in range(5)}
    assert entry_ok, (
        "first rebalance buys exactly the top_frac cut (no prior holdings)"
        f" -- got {sorted(w1)}")

    # T4 (rank 4, at the buy edge) is already held; T5/T6 are NOT held and
    # rank just outside the buy cut but inside the hold band -- the band
    # only protects names ALREADY in the book, it doesn't admit new ones.
    w2 = fn("d2", uni, {"prev_weights": w1})
    band_ok = set(w2) == {f"T{i}" for i in range(5)}
    assert band_ok, (
        "unchanged ranks: no-trade band doesn't add T5/T6 just because they're inside hold_frac"
        f" -- got {sorted(w2)}")

    # T4 slips to rank 6 (still inside hold_frac=0.7 -> top 7) -- a held name
    # must SURVIVE this, where a hard top_frac-only cutoff would sell it.
    preds_dip = {**preds, "T4": preds["T6"] - 0.001}  # T4 now ranks just below T6
    fn_dip = make_alpha_weighted_fn({"d1": preds, "d2": preds_dip}, top_frac=0.5, hold_frac=0.7)
    w1_dip = fn_dip("d1", uni, {"prev_weights": {}})
    w2_dip = fn_dip("d2", uni, {"prev_weights": w1_dip})
    survives_ok = "T4" in w2_dip
    assert survives_ok, (
        "a held name that dips to rank 6/10 (inside hold_frac) is NOT sold"
        f" -- got {sorted(w2_dip)}")

    # A held name that dips PAST hold_frac (e.g. to rank 8/10, outside top 7)
    # must be sold -- the band is a slack, not infinite tolerance.
    preds_crash = {**preds, "T4": -5.0}  # T4 collapses to worst rank
    fn_crash = make_alpha_weighted_fn({"d1": preds, "d2": preds_crash}, top_frac=0.5, hold_frac=0.7)
    w1_crash = fn_crash("d1", uni, {"prev_weights": {}})
    w2_crash = fn_crash("d2", uni, {"prev_weights": w1_crash})
    sold_ok = "T4" not in w2_crash
    assert sold_ok, (
        "a held name that drops outside hold_frac IS sold"
        f" -- got {sorted(w2_crash)}")

    # hold_frac=None reproduces the pre-band (top_frac-only) behavior exactly.
    fn_noband = make_alpha_weighted_fn({"d1": preds, "d2": preds_dip}, top_frac=0.5)
    w1_nb = fn_noband("d1", uni, {"prev_weights": {}})
    w2_nb = fn_noband("d2", uni, {"prev_weights": w1_nb})
    noband_ok = "T4" not in w2_nb  # T4 dipped below top_frac and there's no slack to save it
    assert noband_ok, (
        "hold_frac=None (default) has no slack -- a dip below top_frac sells immediately"
        f" -- got {sorted(w2_nb)}")

    # Weights still sum to 1 and are equal-weighted among the chosen set.
    equal_w_ok = all(abs(v - 1 / len(w2_dip)) < 1e-9 for v in w2_dip.values())
    assert equal_w_ok, "chosen names are equal-weighted"

    # exposure_by_date (plan Phase 3.1c): scales the chosen set down, residual
    # falls through to cash (weights sum to exposure, not 1.0).
    fn_exposed = make_alpha_weighted_fn({"d1": preds}, top_frac=0.5, exposure_by_date={"d1": 0.7})
    w_exposed = fn_exposed("d1", uni, {"prev_weights": {}})
    exposure_scaled_ok = abs(sum(w_exposed.values()) - 0.7) < 1e-9
    assert exposure_scaled_ok, (
        "exposure_by_date scales the chosen set's weights to sum to the cap, not 1.0"
        f" -- sum={sum(w_exposed.values()):.4f}")

    # A date missing from exposure_by_date defaults to full exposure (1.0) --
    # same "no data yet" convention as the rest of the pipeline, not a silent
    # forced-to-cash surprise.
    fn_exposed_missing = make_alpha_weighted_fn({"d1": preds}, top_frac=0.5, exposure_by_date={"d2": 0.7})
    w_missing = fn_exposed_missing("d1", uni, {"prev_weights": {}})
    default_full_ok = abs(sum(w_missing.values()) - 1.0) < 1e-9
    assert default_full_ok, (
        "a date missing from exposure_by_date defaults to full (1.0) exposure"
        f" -- sum={sum(w_missing.values()):.4f}")



def test_tied_predictions_do_not_depend_on_universe_order():
    """The universe is a set, so its order changes per process: ties must not follow it."""
    fn = make_alpha_weighted_fn({"d": dict.fromkeys("ABCD", 0.1)}, top_frac=0.5)
    assert set(fn("d", list("ABCD"), {})) == set(fn("d", list("DCBA"), {})) == {"A", "B"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
