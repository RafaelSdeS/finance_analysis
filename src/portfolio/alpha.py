"""
alpha.py -- Stage A forecaster: LightGBM regression on the forward excess return over CDI,
retrained at each rebalance on an expanding window. A row is used only if its label window
closed at least `embargo_days` before the prediction date (purge + embargo, Lopez de Prado).

NaNs go in as they are: LightGBM learns a split direction for missing values.
"""

import lightgbm as lgb
import pandas as pd

from src.portfolio.features import feature_columns

DEFAULT_EMBARGO_DAYS = 21  # ~1 trading month, absorbs serial correlation at the boundary

# Out-of-sample rank-IC falls as trees are added on this weak signal (0.112 at 50, 0.042 at 2000).
DEFAULT_N_ESTIMATORS = 50

# Forward return shouldn't decrease as equities get cheaper relative to SELIC. The constraint
# keeps trees from fitting a raw rate threshold to a single hiking cycle.
MONOTONE_FEATURE = "earnings_yield_vs_selic"


def model_params() -> dict:
    """LightGBM settings of every fit. deterministic + force_row_wise: the same trees whatever the
    thread count or the machine."""
    return {"objective": "regression", "verbosity": -1, "n_estimators": DEFAULT_N_ESTIMATORS,
            "random_state": 0, "deterministic": True, "force_row_wise": True}


def _purge_embargo_mask(df: pd.DataFrame, as_of: pd.Timestamp, embargo_days: int) -> pd.Series:
    """Rows whose label was known at least `embargo_days` before `as_of`."""
    return df["label"].notna() & (df["label_close"] <= as_of - pd.Timedelta(days=embargo_days))


def fit(df: pd.DataFrame, as_of: pd.Timestamp, embargo_days: int = DEFAULT_EMBARGO_DAYS,
        min_train_rows: int = 500, **lgb_params):
    """Fit on the purged and embargoed window as of `as_of`. `df` needs label, label_close (both
    from labels.py) and every column of feature_columns(). None if there are fewer than
    `min_train_rows`."""
    train_df = df.loc[_purge_embargo_mask(df, as_of, embargo_days)]
    if len(train_df) < min_train_rows:
        return None

    cols = feature_columns()
    monotone = [1 if c == MONOTONE_FEATURE else 0 for c in cols]
    model = lgb.LGBMRegressor(monotone_constraints=monotone, **{**model_params(), **lgb_params})
    model.fit(train_df[cols], train_df["label"])
    return model


def predict(model, df: pd.DataFrame, as_of: pd.Timestamp) -> pd.Series:
    """Predicted alpha by ticker for the rows dated exactly `as_of`; empty if there are none."""
    predict_df = df[df["trade_date"] == as_of]
    if predict_df.empty:
        return pd.Series(dtype=float)
    cols = feature_columns()
    preds = model.predict(predict_df[cols])
    return pd.Series(preds, index=predict_df["ticker"].to_numpy())


def walk_forward_predict(df: pd.DataFrame, rebalance_dates, embargo_days: int = DEFAULT_EMBARGO_DAYS,
                          min_train_rows: int = 500, **lgb_params) -> pd.DataFrame:
    """Retrain at each rebalance date and predict that date's cross-section. Returns a long
    DataFrame[date, ticker, alpha]; dates without enough training history are skipped."""
    rows = []
    for t in rebalance_dates:
        model = fit(df, t, embargo_days, min_train_rows, **lgb_params)
        if model is None:
            print(f"  [{t.date()}] skipped -- not enough purged training history yet")
            continue
        preds = predict(model, df, t)
        print(f"  [{t.date()}] trained, predicted {len(preds)} tickers")
        rows.extend({"date": t, "ticker": tkr, "alpha": a} for tkr, a in preds.items())
    return pd.DataFrame(rows, columns=["date", "ticker", "alpha"])


def by_date(preds: pd.DataFrame) -> dict:
    """walk_forward_predict()'s long frame as {date: {ticker: alpha}}, what the weights_fns take."""
    return {d: g.set_index("ticker")["alpha"].to_dict() for d, g in preds.groupby("date")}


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
