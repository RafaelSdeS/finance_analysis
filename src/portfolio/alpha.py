"""
alpha.py -- Stage A forecaster: LightGBM regression on the forward excess return over CDI,
retrained at each rebalance on an expanding window. A row is used only if its label window
closed at least `embargo_days` before the prediction date (purge + embargo, Lopez de Prado).

NaNs go in as they are: LightGBM learns a split direction for missing values.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.portfolio.features import feature_columns

DEFAULT_EMBARGO_DAYS = 21  # ~1 trading month, absorbs serial correlation at the boundary

# Out-of-sample rank-IC falls as trees are added on this weak signal (0.112 at 50, 0.042 at 2000).
DEFAULT_N_ESTIMATORS = 50

# Forward return shouldn't decrease as equities get cheaper relative to SELIC. The constraint
# keeps trees from fitting a raw rate threshold to a single hiking cycle.
MONOTONE_FEATURE = "earnings_yield_vs_selic"


def _global_trading_dates(df: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(sorted(df["trade_date"].unique()))


def _label_close_dates(trade_dates: pd.Series, global_dates: pd.DatetimeIndex,
                        horizon_td: int) -> pd.Series:
    """Date each row's label window closes, on the whole market's calendar; NaT near the end of
    history. labels.py uses each ticker's own rows, so this is approximate for halted tickers,
    and the embargo absorbs the difference."""
    pos = global_dates.searchsorted(trade_dates.to_numpy())
    close_pos = pos + horizon_td
    valid = close_pos < len(global_dates)
    closes = np.where(valid, global_dates[np.clip(close_pos, 0, len(global_dates) - 1)], np.datetime64("NaT"))
    return pd.Series(closes, index=trade_dates.index)


def _purge_embargo_mask(df: pd.DataFrame, as_of: pd.Timestamp, horizon_td: int,
                         embargo_days: int, close_dates: pd.Series | None = None) -> pd.Series:
    """Rows whose label window closed at least `embargo_days` before `as_of`. `close_dates`: a
    precomputed _label_close_dates(), which doesn't depend on `as_of`."""
    if close_dates is None:
        global_dates = _global_trading_dates(df)
        close_dates = _label_close_dates(df["trade_date"], global_dates, horizon_td)
    cutoff = as_of - pd.Timedelta(days=embargo_days)
    return df["label"].notna() & close_dates.notna() & (close_dates <= cutoff)


def fit(df: pd.DataFrame, as_of: pd.Timestamp, horizon_td: int,
        embargo_days: int = DEFAULT_EMBARGO_DAYS, min_train_rows: int = 500,
        close_dates: pd.Series | None = None, **lgb_params):
    """Fit on the purged and embargoed window as of `as_of`. `df` needs ticker, trade_date, label
    and every column of feature_columns(). None if there are fewer than `min_train_rows`."""
    train_df = df.loc[_purge_embargo_mask(df, as_of, horizon_td, embargo_days, close_dates)]
    if len(train_df) < min_train_rows:
        return None

    cols = feature_columns(include_sector=False)
    monotone = [1 if c == MONOTONE_FEATURE else 0 for c in cols]
    params = {"objective": "regression", "verbosity": -1, "monotone_constraints": monotone,
              "n_estimators": DEFAULT_N_ESTIMATORS}
    params.update(lgb_params)

    model = lgb.LGBMRegressor(**params)
    model.fit(train_df[cols], train_df["label"])
    return model


def predict(model, df: pd.DataFrame, as_of: pd.Timestamp) -> pd.Series:
    """Predicted alpha by ticker for the rows dated exactly `as_of`; empty if there are none."""
    predict_df = df[df["trade_date"] == as_of]
    if predict_df.empty:
        return pd.Series(dtype=float)
    cols = feature_columns(include_sector=False)
    preds = model.predict(predict_df[cols])
    return pd.Series(preds, index=predict_df["ticker"].to_numpy())


def walk_forward_predict(df: pd.DataFrame, rebalance_dates, horizon_td: int,
                          embargo_days: int = DEFAULT_EMBARGO_DAYS,
                          min_train_rows: int = 500, **lgb_params) -> pd.DataFrame:
    """Retrain at each rebalance date and predict that date's cross-section. Returns a long
    DataFrame[date, ticker, alpha]; dates without enough training history are skipped."""
    global_dates = _global_trading_dates(df)
    close_dates = _label_close_dates(df["trade_date"], global_dates, horizon_td)
    rows = []
    for t in rebalance_dates:
        model = fit(df, t, horizon_td, embargo_days, min_train_rows, close_dates=close_dates, **lgb_params)
        if model is None:
            print(f"  [{t.date()}] skipped -- not enough purged training history yet")
            continue
        preds = predict(model, df, t)
        print(f"  [{t.date()}] trained, predicted {len(preds)} tickers")
        rows.extend({"date": t, "ticker": tkr, "alpha": a} for tkr, a in preds.items())
    return pd.DataFrame(rows, columns=["date", "ticker", "alpha"])


def shrink_alpha(alpha_series: pd.Series, factor: float) -> pd.Series:
    """Shrink alpha toward 0: factor 0 leaves it as is, 1 ignores the model. Keeps one noisy
    estimate from dominating the allocation (mean-variance "error maximization", Michaud 1989)."""
    return alpha_series * (1 - factor)


def rank_ic(predictions: pd.DataFrame, df: pd.DataFrame) -> pd.Series:
    """Spearman correlation between predicted alpha and the realized label, per rebalance date.
    Its mean is the headline out-of-sample diagnostic."""
    merged = predictions.merge(
        df[["ticker", "trade_date", "label"]],
        left_on=["ticker", "date"], right_on=["ticker", "trade_date"], how="left",
    ).dropna(subset=["label"])
    return merged.groupby("date").apply(
        lambda g: g["alpha"].corr(g["label"], method="spearman"), include_groups=False
    )
