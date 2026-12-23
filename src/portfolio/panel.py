"""panel.py -- what every portfolio driver loads first: the feature panel restricted to the
point-in-time liquid universe, labeled, plus the BOVA11 and CDI reference curves."""

import json

import pandas as pd

from src.build_dataset.paths import OUTPUT_PATH, PRICES_DIR, SPLIT_CONFIG_PATH
from src.build_dataset.terminal_events import load_terminal_events
from src.portfolio import universe
from src.portfolio.backtest import buy_and_hold_curve, cdi_curve
from src.portfolio.features import feature_columns
from src.portfolio.labels import forward_excess_return

WINDOW_CHOICES = ("train", "trainval", "test", "full")


def window_bounds(window: str) -> tuple:
    """(truncate_end, eval_start) for a --window choice. They do different things:

    `truncate_end` (train/trainval) hides everything after a date from the whole run: universe,
    training and trading. That is what a leak-free parameter search needs.

    `eval_start` (test) only restricts which dates are scored. The model still retrains through
    the full history, as in production.

    `full`: both None.
    """
    if window == "full":
        return None, None
    split = json.loads(SPLIT_CONFIG_PATH.read_text())
    train_end, val_end = pd.Timestamp(split["train_end"]), pd.Timestamp(split["val_end"])
    if window == "train":
        return train_end, None
    if window == "trainval":
        return val_end, None
    if window == "test":
        return None, val_end
    raise ValueError(f"unknown window {window!r}, choose from {WINDOW_CHOICES}")


def load_panel(top_n: int, horizon_td: int, rebalance_freq: str = "Q", extra_cols=(),
               truncate_end: pd.Timestamp | None = None):
    """(df, membership, rebalance_dates). `df` holds the model features plus `extra_cols` and
    `label`. `truncate_end` drops later rows before anything is computed from them."""
    print("Loading dataset (full feature set)...")
    cols = {"ticker", "trade_date", "adj_close", "traded_amount", *feature_columns(include_sector=False),
            *extra_cols}
    df = pd.read_parquet(OUTPUT_PATH, columns=sorted(cols))
    if truncate_end is not None:
        df = df[df["trade_date"] <= truncate_end]
        print(f"  truncated input to <= {truncate_end.date()} ({len(df)} rows) -- "
              f"simulates design-time, nothing after this date exists yet")

    print(f"Building point-in-time liquid universe (top_n={top_n}, rebalance_freq={rebalance_freq})...")
    membership = universe.liquid_universe(df[["ticker", "trade_date", "traded_amount"]],
                                          top_n=top_n, rebalance_freq=rebalance_freq)
    df = universe.restrict_to_universe(df, membership)
    print(f"  restricted to {len(df)} rows, {df['ticker'].nunique()} tickers ever in the universe")

    print(f"Building the {horizon_td}-day forward-excess-return label...")
    df["label"] = forward_excess_return(df, horizon_td=horizon_td, terminal_events=load_terminal_events())
    return df, membership, universe.rebalance_dates(membership)


def reference_curves(index: pd.DatetimeIndex, cdi: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """(BOVA11 buy-and-hold, 100% CDI) equity curves over `index`."""
    bova = pd.read_parquet(PRICES_DIR / "BOVA11.parquet", columns=["trade_date", "adj_close"])
    return (buy_and_hold_curve(bova.set_index("trade_date")["adj_close"].reindex(index).ffill()),
            cdi_curve(cdi[cdi["trade_date"].isin(index)]))
