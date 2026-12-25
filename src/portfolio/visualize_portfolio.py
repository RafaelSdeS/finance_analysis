"""
visualize_portfolio.py -- interactive dashboard of a saved alpha-sort run: equity curve vs.
baselines, drawdown, weights over time and turnover. No retraining.

run_alpha_diagnostic.py saves one automatically.

Run: python -m src.portfolio.visualize_portfolio [--run PATH] [--top-holdings 15]
(default --run: the latest saved run)
"""

import argparse
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.portfolio import artifacts
from src.portfolio.panel import reference_curves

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


def main(run: str | None = None, top_holdings: int = 15) -> Path:
    """Write the dashboard, named after the run it shows, and return its path."""
    path = Path(run) if run else artifacts.latest_run()
    saved = artifacts.load_run(path)
    cdi = saved["cdi_series"].rename("cdi").rename_axis("trade_date").reset_index()
    bova_curve, cdi_only_curve = reference_curves(saved["alpha_curve"].index, cdi)
    fig = build_dashboard(saved["alpha_curve"], saved["alpha_log"], saved["eq_curve"], bova_curve, cdi_only_curve,
                           saved["config"]["top_frac"], saved["config"]["hold_frac"], top_holdings)
    out = REPORT_DIR / f"portfolio_dashboard_{path.name}.html"
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    fig.write_html(out)
    print(f"Dashboard saved to {out}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="run directory (default: most recent)")
    parser.add_argument("--top-holdings", type=int, default=15, help="how many tickers to show individually")
    main(**vars(parser.parse_args()))
