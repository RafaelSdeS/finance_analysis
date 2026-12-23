"""
visualize_portfolio.py -- interactive dashboard of the alpha-sort strategy: equity curve vs.
baselines, drawdown, weights over time and turnover.

run_alpha_diagnostic.py saves one automatically. Run this directly to redraw with other
parameters.

Run: python -m src.portfolio.visualize_portfolio [--top-n 50] [--horizon-td 252]
    [--top-frac 0.6] [--hold-frac 0.75] [--top-holdings 15]
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.portfolio import alpha
from src.portfolio.backtest import equal_weight_fn, make_alpha_weighted_fn, run_backtest
from src.portfolio.panel import load_panel, reference_curves

REPORT_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "reports"


def positions_over_time(log: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """Target weights (rebalance date x ticker): the top_n by average weight, 'Other' and 'Cash'."""
    wide = pd.DataFrame(log["weights"].tolist(), index=log["date"]).fillna(0.0)
    top = wide.mean().sort_values(ascending=False).head(top_n).index.tolist()
    out = wide[top].copy()
    out["Other"] = wide.drop(columns=top).sum(axis=1)
    out["Cash"] = 1.0 - wide.sum(axis=1)
    return out


def build_dashboard(alpha_curve: pd.Series, alpha_log: pd.DataFrame, eq_curve: pd.Series,
                     bova_curve: pd.Series, cdi_only_curve: pd.Series,
                     top_frac: float, hold_frac: float, top_holdings: int = 15) -> go.Figure:
    positions = positions_over_time(alpha_log, top_n=top_holdings)

    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, row_heights=[0.35, 0.15, 0.35, 0.15],
        vertical_spacing=0.04,
        subplot_titles=(
            "Equity curve (log scale)", "Drawdown",
            f"Positions over time (top {top_holdings} + Other + Cash)", "Turnover per rebalance",
        ),
    )

    for name, curve in [
        (f"Alpha-sort (top {top_frac:.0%}/hold {hold_frac:.0%})", alpha_curve),
        ("Equal-weight", eq_curve),
        ("BOVA11 (buy & hold)", bova_curve),
        ("100% CDI", cdi_only_curve),
    ]:
        fig.add_trace(go.Scatter(x=curve.index, y=curve.values, name=name, mode="lines"), row=1, col=1)
    fig.update_yaxes(type="log", row=1, col=1)

    for name, curve in [("Alpha-sort", alpha_curve), ("Equal-weight", eq_curve)]:
        dd = curve / curve.cummax() - 1
        fig.add_trace(go.Scatter(x=dd.index, y=dd.values, name=f"{name} drawdown",
                                  mode="lines", showlegend=True), row=2, col=1)

    for col in positions.columns:
        fig.add_trace(go.Scatter(x=positions.index, y=positions[col], name=col,
                                  mode="lines", stackgroup="positions"), row=3, col=1)

    fig.add_trace(go.Bar(x=alpha_log["date"], y=alpha_log["turnover"], name="Turnover"), row=4, col=1)

    fig.update_layout(height=1400, title="Portfolio Dashboard -- Alpha-Sort vs Baselines",
                       hovermode="x unified", legend=dict(groupclick="togglegroup"))
    return fig


def save_dashboard(fig: go.Figure, tag: str = "") -> Path:
    """Timestamped, non-overwriting save -- each training run keeps its own
    dashboard on disk instead of clobbering the last one."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    suffix = f"_{tag}" if tag else ""
    path = REPORT_DIR / f"portfolio_dashboard_{stamp}{suffix}.html"
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    fig.write_html(path)
    return path


def main(top_n: int = 50, horizon_td: int = 252, top_frac: float = 0.6,
         hold_frac: float = 0.75, top_holdings: int = 15):
    df, membership, reb_dates = load_panel(top_n, horizon_td)
    print(f"Walk-forward training/prediction across {len(reb_dates)} rebalance dates...")
    preds = alpha.walk_forward_predict(df, reb_dates, horizon_td=horizon_td)
    preds_by_date = {d: g.set_index("ticker")["alpha"].to_dict() for d, g in preds.groupby("date")}
    alpha_fn = make_alpha_weighted_fn(preds_by_date, top_frac=top_frac, hold_frac=hold_frac)

    prices = df[["ticker", "trade_date", "adj_close"]]
    cdi = df[["trade_date", "cdi"]].drop_duplicates().sort_values("trade_date")

    print("Running alpha-sort and equal-weight baseline...")
    alpha_curve, alpha_log = run_backtest(prices, cdi, membership, alpha_fn)
    eq_curve, _ = run_backtest(prices, cdi, membership, equal_weight_fn)

    print("Loading BOVA11 / 100% CDI baselines...")
    bova_curve, cdi_only_curve = reference_curves(alpha_curve.index, cdi)

    print("Building dashboard...")
    fig = build_dashboard(alpha_curve, alpha_log, eq_curve, bova_curve, cdi_only_curve,
                           top_frac, hold_frac, top_holdings)
    path = save_dashboard(fig, tag="manual")
    print(f"Wrote {path}")
    fig.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-n", type=int, default=50)
    parser.add_argument("--horizon-td", type=int, default=252)
    parser.add_argument("--top-frac", type=float, default=0.6)
    parser.add_argument("--hold-frac", type=float, default=0.75)
    parser.add_argument("--top-holdings", type=int, default=15, help="how many tickers to show individually")
    args = parser.parse_args()
    main(top_n=args.top_n, horizon_td=args.horizon_td, top_frac=args.top_frac,
         hold_frac=args.hold_frac, top_holdings=args.top_holdings)
