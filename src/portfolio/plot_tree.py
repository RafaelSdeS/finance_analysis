"""
plot_tree.py -- draws one tree of the alpha model with graphviz. The model is the sum of many;
this shows what a single sequence of splits looks like.

Run: python -m src.portfolio.plot_tree [--top-n 50] [--horizon-td 252] [--tree-index 0]
"""

import argparse
from pathlib import Path

import lightgbm as lgb

from src.portfolio import alpha
from src.portfolio.panel import load_panel

OUT_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "models"


def main(top_n: int, horizon_td: int, tree_index: int):
    panel = load_panel(top_n, horizon_td)
    as_of = panel.reb_dates[-1]  # latest rebalance -- the model with the most training history
    print(f"Fitting one model as of {as_of.date()}...")
    model = alpha.fit(panel.df, as_of)
    if model is None:
        raise SystemExit("Not enough purged training history at this as_of date.")

    graph = lgb.create_tree_digraph(model, tree_index=tree_index)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rendered = graph.render(OUT_DIR / f"alpha_tree_{tree_index}", format="png", cleanup=True)
    print(f"Wrote {rendered} (tree {tree_index} of {model.n_estimators_})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-n", type=int, default=50)
    parser.add_argument("--horizon-td", type=int, default=252)
    parser.add_argument("--tree-index", type=int, default=0)
    main(**vars(parser.parse_args()))
