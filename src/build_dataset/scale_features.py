"""
scale_features.py — fits the feature scaler on training data only and saves it.

The boundary comes from split_config.json as a FitWindow (manifest.iter_fit_windows), never from
a hardcoded date. One window writes data/processed/scalers/{feature_scaler.joblib,
scaler_metadata.json}; several write one subdirectory per fold_id.

Fat-tailed ratios get RobustScaler (median/IQR), which leaves NaN as NaN. Everything else passes
through: percentiles, z-scores and flags are already bounded.

    python -m src.build_dataset.scale_features
"""

import json

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler

from .manifest import LOOKAHEAD_TAINTED_COLS, FitWindow, iter_fit_windows
from .paths import OUTPUT_PATH, SCALER_DIR, SPLIT_CONFIG_PATH

SCALER_PATH = SCALER_DIR / "feature_scaler.joblib"
METADATA_PATH = SCALER_DIR / "scaler_metadata.json"

# Fat-tailed, unitless columns; everything else passes through.
RATIO_COLUMNS = [
    "pl", "pvp", "ev_ebitda", "ev_ebit", "p_ebitda", "p_ebit", "p_sr", "p_assets",
    "lpa", "vpa",
    "gross_margin", "net_margin", "net_margin_q", "ebitda_margin", "ebit_margin",
    "roe", "roe_q", "roa", "roic", "ebit_over_assets", "asset_turnover",
    "current_ratio", "cash_ratio", "net_debt_to_assets", "working_capital_ratio",
    "debt_equity", "net_debt_equity", "net_debt_ebitda", "net_debt_ebit",
    "cagr_revenue_5y_final", "cagr_earnings_5y_final",
    "book_to_market", "earnings_yield",
    "revenue_growth_yoy", "earnings_growth_yoy", "ebitda_growth_yoy",
    "total_assets_growth_yoy", "total_debt_growth_yoy",
    "gross_margin_yoy_1q", "net_margin_yoy_1q", "roe_yoy_1q", "roa_qoq",
    "debt_equity_qoq", "current_ratio_qoq",
    "peg_ratio", "pvp_to_roe_ratio", "earnings_yield_vs_selic",
    "payout_ratio", "dividend_coverage_ratio", "revenue_per_earning",
    "revenue_vs_earnings_growth_delta",
    "roe_trend_4q", "margin_trend_4q", "debt_trend_4q", "roa_trend_4q",
    "gross_margin_trend_4q", "current_ratio_trend_4q",
    "volatility_ratio_20_60", "volume_ratio_20d", "amihud_illiquidity", "turnover_ratio",
]


def build_scaler(ratio_columns=RATIO_COLUMNS) -> ColumnTransformer:
    ct = ColumnTransformer(
        transformers=[("robust", RobustScaler(), ratio_columns)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    return ct.set_output(transform="pandas")


def transform_features(ct: ColumnTransformer, df: pd.DataFrame) -> pd.DataFrame:
    """Apply a fitted scaler and restore the column order, which ColumnTransformer changes by
    grouping columns per transformer."""
    scaled = ct.transform(df)
    return scaled[df.columns]


def fit_scaler(dataset: pd.DataFrame, window: FitWindow, ratio_columns=RATIO_COLUMNS) -> ColumnTransformer:
    """Fit on rows inside `window` (fit_start < trade_date <= fit_end; None = from the start)."""
    in_window = dataset["trade_date"] <= window.fit_end
    if window.fit_start is not None:
        in_window &= dataset["trade_date"] > window.fit_start
    train = dataset[in_window]

    ct = build_scaler(ratio_columns)
    ct.fit(train)
    return ct


def fit_scaler_on_train_split(dataset: pd.DataFrame) -> ColumnTransformer:
    """Fit on the first window of split_config.json. For multi-window configs use
    iter_fit_windows() + fit_scaler()."""
    split_config = json.loads(SPLIT_CONFIG_PATH.read_text())
    window = iter_fit_windows(split_config)[0]
    return fit_scaler(dataset, window)


def _window_to_json(window: FitWindow) -> dict:
    return {
        "fold_id": window.fold_id,
        "fit_start": str(window.fit_start.date()) if window.fit_start is not None else None,
        "fit_end": str(window.fit_end.date()),
    }


def write_scaler_metadata(ct: ColumnTransformer, window: FitWindow, metadata_path=METADATA_PATH) -> None:
    """Record what was fitted, read from the transformer itself, and on which window, so a
    mismatch with the current split can be detected."""
    robust = ct.named_transformers_["robust"]
    metadata = {
        "method": "RobustScaler",
        "fit_window": _window_to_json(window),
        "scaled_columns": list(RATIO_COLUMNS),
        "center": dict(zip(RATIO_COLUMNS, robust.center_.tolist())),
        "scale": dict(zip(RATIO_COLUMNS, robust.scale_.tolist())),
        "passthrough_columns": [c for c in ct.feature_names_in_ if c not in RATIO_COLUMNS],
        # passed through, but never to be used as features
        "lookahead_tainted_columns": [c for c in LOOKAHEAD_TAINTED_COLS if c in ct.feature_names_in_],
    }
    metadata_path.write_text(json.dumps(metadata, indent=1))
    print(f"Scaler metadata saved to: {metadata_path}")


def main():
    dataset = pd.read_parquet(OUTPUT_PATH)
    split_config = json.loads(SPLIT_CONFIG_PATH.read_text())
    windows = iter_fit_windows(split_config)

    for window in windows:
        scaler_dir = SCALER_DIR if len(windows) == 1 else SCALER_DIR / window.fold_id
        scaler_dir.mkdir(parents=True, exist_ok=True)

        ct = fit_scaler(dataset, window)
        scaler_path = scaler_dir / "feature_scaler.joblib"
        joblib.dump(ct, scaler_path)
        print(f"Scaler saved to: {scaler_path}")

        write_scaler_metadata(ct, window, scaler_dir / "scaler_metadata.json")


if __name__ == "__main__":
    main()
