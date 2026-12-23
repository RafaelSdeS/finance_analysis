"""clean.py — final pass: dedupe, inf->NaN, sort."""

import numpy as np


def clean_dataset(df):

    print()
    print("=" * 80)
    print("CLEANING DATASET")
    print("=" * 80)

    before = len(df)
    # In place, because this runs per row group while the caller still holds the frame.
    # drop_duplicates() factorizes all ~160 columns, so first look for repeated (ticker,
    # trade_date) keys and compare whole rows only among those.
    key = ["ticker", "trade_date"]
    dupes = df.duplicated(subset=key, keep=False)
    if dupes.any():
        # identical rows share a key, so the verdict is the same as over the whole frame
        dupes.loc[dupes] = df.loc[dupes].duplicated().to_numpy()
        df.drop(index=df.index[dupes], inplace=True)
        df.reset_index(drop=True, inplace=True)
    print(f"Removed duplicates: {before - len(df)}")

    # Zero denominators give inf; store NaN. One column at a time, to avoid copying every numeric
    # column at once.
    n_inf = 0
    for col in df.select_dtypes(include="floating").columns:
        mask = np.isinf(df[col].to_numpy())
        if mask.any():
            n_inf += int(mask.sum())
            df.loc[mask, col] = np.nan
    print(f"Replaced inf/-inf with NaN: {n_inf}")

    # Row groups normally arrive sorted, and checking is much cheaper than sorting again.
    if not (df["ticker"].is_monotonic_increasing
            and df.groupby("ticker", sort=False)["trade_date"].is_monotonic_increasing.all()):
        df.sort_values(["ticker", "trade_date"], ignore_index=True, inplace=True)

    return df
