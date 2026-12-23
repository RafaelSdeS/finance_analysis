"""
terminal_events.py -- realized payoff for BR tickers that die inside the built panel, from
CVM's cancellation registry (data_collection/cvm/delistings.py). Without it a delisted
ticker's forward-return label is NaN.

Renames and mergers spliced by continuity.py never reach this module as dead. For the rest:

  - sit == 'ATIVO': the ticker stopped but the company is still registered, i.e. an unspliced
    rename or share-class consolidation. No payoff; see find_rename_candidates().
  - a resolved MOTIVO_CANCEL: bankruptcy/liquidation pays 0; any other reason (voluntary
    cancellation, incorporation, merger) pays the last observed adj_close. Most BR tickers
    that die in the panel die RISING (median +2.9% over the final 60 trading days): the
    dominant event is acquisition at a premium, not wipeout.
  - unresolvable (no crosswalk match or registry row): stays NaN.

build_ml_dataset.main() runs this at the end. Standalone, on an already built panel:
    python -m src.build_dataset.terminal_events
"""

import pandas as pd

from src.data_collection.cvm.delistings import build_delist_events
from src.data_collection.cvm.delistings import OUTPUT_PATH as DELIST_EVENTS_PATH

from .paths import OUTPUT_PATH, TERMINAL_EVENTS_PATH
from .quality_filters import STALE_TICKER_DAYS

# Registry reasons that mean the equity was wiped out. Every other resolved reason counts as
# "acquired" and pays the last observed price (see module docstring).
FAILURE_REASONS = {
    "LIQUIDAÇÃO EXTRAJUDICIAL",
    "ELISÃO POR EXTINÇÃO DA CIA",
    "CANCELAMENTO DE OFÍCIO",
}


def _dead_tickers(df: pd.DataFrame) -> set:
    """Tickers whose series ended well before the panel's last date (STALE_TICKER_DAYS, the
    same threshold quality_filters.py uses)."""
    last = df.groupby("ticker")["trade_date"].max()
    end = df["trade_date"].max()
    return set(last[(end - last).dt.days > STALE_TICKER_DAYS].index)


def build_terminal_events(df: pd.DataFrame, delist_events: pd.DataFrame) -> pd.DataFrame:
    """One row per dead ticker with a resolvable CVM cancellation reason.

    df: the built panel (ticker, trade_date, adj_close). Only tickers that died inside it count.

    Returns columns: ticker, delist_date, event_type ('failure'|'acquired'),
    terminal_payoff.
    """
    dead = _dead_tickers(df)
    events = delist_events[
        delist_events["ticker"].isin(dead) & (delist_events["sit"] != "ATIVO")
    ].dropna(subset=["motivo_cancel"]).copy()

    last_close = (
        df[df["adj_close"] > 0]
        .sort_values("trade_date")
        .groupby("ticker")["adj_close"].last()
        .rename("last_adj_close")
    )
    events = events.merge(last_close, on="ticker", how="inner")

    events["event_type"] = events["motivo_cancel"].apply(
        lambda m: "failure" if m in FAILURE_REASONS else "acquired"
    )
    events["terminal_payoff"] = events["last_adj_close"].where(events["event_type"] == "acquired", 0.0)

    return events[["ticker", "delist_date", "event_type", "terminal_payoff"]].reset_index(drop=True)


# Hand-verified outcomes for tickers whose company CVM still lists as ATIVO/SUSPENSO, with no
# motivo_cancel, although the ticker stopped trading and the outcome is public.
#   "failure":  bankruptcy/liquidation, payoff 0.
#   "acquired": buyout, merger or going-private offer, payoff = last observed adj_close.
#               For stock-swap mergers that is an approximation: the true payoff is the
#               successor's later share value.
#
# Researched and deliberately NOT listed, nor spliced in ticker_continuity.json:
#   - CELP5/6/7 -> EQPA5/6/7: preferred classes that traded in parallel with CELP3, with no
#     surviving successor that has fundamentals.
#   - LIQO3 -> ATMP3 -> CTAX3 (Contax -> Liq -> Atma -> Contax): the code CTAX3 was used in two
#     separate eras. continuity.py assumes each code is used once, so splicing this chain
#     would resolve CTAX3 to its 2005 era and silently delete the LIQO3 leg.
#   - CNTO3 -> SBFG3 and NINJ3 -> ARND3: the vendor already backfilled the full history under
#     the new code; splicing would count it twice.
#   - AZUL4: ongoing debt-to-equity restructuring, no confirmed payoff or dilution ratio.
#   - AESB3, AGXY3, AHEB5/6, BOBR4, CEED4, CSRN3/5/6, CTSA3/4, MTSA3, YBRA4: still trading;
#     our collection stopped, not the ticker.
#   - Oi, Rossi, Bardella, João Fortes, Coteminas, Mendes Júnior: still in crisis, no outcome.
MANUAL_TERMINAL_EVENTS = {
    "BPHA3": "failure",   # Brasil Pharma: bankruptcy decreed Jun 2019 (2nd Bankruptcy Court of SP)
    "SLED3": "failure",   # Saraiva: falência decreed Oct 2023
    "SLED4": "failure",   # Saraiva: falência decreed Oct 2023
    "FRTA3": "failure",   # Pomifrutas: autofalência Apr 2024, assets auctioned
    "TEKA3": "failure",   # Teka: RJ since 2012 failed, bankruptcy decreed ~Feb 2025
    "TEKA4": "failure",   # Teka: RJ since 2012 failed, bankruptcy decreed ~Feb 2025
    "ENBR3": "acquired",  # EDP going-private tender offer, settled Jul 2023 at R$23.73/share
    "CPRE3": "acquired",  # CPFL Energias Renováveis OPA, concluded Jun 2020 at R$18.24/share
    "PRBC4": "acquired",  # Parana Banco 2017 OPA at R$11.59/share
    "CEPE3": "acquired",  # Celpe: Neoenergia OPA + Eletrobras stake auction Oct 2022, ~R$42-46
    "CEPE5": "acquired",  # Celpe: Neoenergia OPA + Eletrobras stake auction Oct 2022, ~R$42-46
    "CEPE6": "acquired",  # Celpe: Neoenergia OPA + Eletrobras stake auction Oct 2022, ~R$42-46
    "ELPL3": "acquired",  # Eletropaulo: Enel OPA to cancel registration, notice ~Oct 2019
    "EEEL3": "acquired",  # CEEE-T: CPFL privatization auction Jul 2021 (57% premium) + tag-along OPA
    "EEEL4": "acquired",  # CEEE-T: CPFL privatization auction Jul 2021 (57% premium) + tag-along OPA
    "OMGE3": "acquired",  # Omega Geração: 100% stock-swap into Omega Energia (now Serena/MEGA3)
    "IGTA3": "acquired",  # Iguatemi: 100% stock-swap into Jereissati's Iguatemi S.A. (IGTI11)
    "CESP3": "acquired",  # CESP: incorporated into VTRM Energia, successor Auren Energia (AURE3)
    "CESP5": "acquired",  # CESP: incorporated into VTRM Energia, successor Auren Energia (AURE3)
    "BRFS3": "acquired",  # BRF: merged into Marfrig/MBRF3 Sep 2025 at 0.8521 share each. KNOWN
                          # BIAS: last price (R$17.95) is ~29% above the swap value (~R$13.9).
                          # MBRF3 traded independently before, so it isn't spliced.
    "CIEL3": "acquired",  # Cielo: going-private OPA, R$5.82/share cash, Aug 2024
    "KRSA3": "acquired",  # Kora Saúde: controlling-holder OPA, R$8.80/share cash, Feb 2025
    "JPSA3": "acquired",  # Jereissati: stock-swap into Iguatemi S.A. (IGTI11), Nov 2021, the same
                          # transaction as IGTA3 above (7 JPSA3 -> 1 IGTI11)
    "JBSS3": "acquired",  # JBS: left B3 Jun 2025 for the NYSE dual listing, 2 JBSS3 -> 1 BDR
                          # (JBSS32), which we don't track. Value-preserving conversion.
    "GPCP3": "acquired",  # GPC renamed Dexxos Jun 2021. Successor code DEXP3 belonged to another
                          # company since 2000, so it can't be spliced; last price approximates.
    "FJTA4": "acquired",  # Forjas Taurus renamed Taurus Armas Nov 2019. Successor code TASA4
                          # belonged to another company since 2000, so it can't be spliced.
}


def apply_manual_overrides(df: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Append MANUAL_TERMINAL_EVENTS for tickers the registry couldn't resolve; registry rows
    win on overlap. delist_date is the last trade date with a positive adj_close, since no
    CVM cancellation date exists for these.
    """
    new_tickers = [t for t in MANUAL_TERMINAL_EVENTS if t not in set(events["ticker"])]
    if not new_tickers:
        return events

    last = (
        df[df["ticker"].isin(new_tickers) & (df["adj_close"] > 0)]
        .sort_values("trade_date")
        .groupby("ticker")
        .agg(delist_date=("trade_date", "last"), last_adj_close=("adj_close", "last"))
    )

    rows = [
        {
            "ticker": ticker,
            "delist_date": last.loc[ticker, "delist_date"],
            "event_type": event_type,
            "terminal_payoff": 0.0 if event_type == "failure" else last.loc[ticker, "last_adj_close"],
        }
        for ticker, event_type in MANUAL_TERMINAL_EVENTS.items()
        if ticker in new_tickers and ticker in last.index
    ]
    if not rows:
        return events
    return pd.concat([events, pd.DataFrame(rows)], ignore_index=True)


def find_rename_candidates(df: pd.DataFrame, delist_events: pd.DataFrame) -> pd.DataFrame:
    """Dead tickers whose company is still ATIVO at CVM, paired with every other ticker of the
    same cnpj still trading in df: candidates for hand-adding to ticker_continuity.json.

    Report only, never auto-applied: rename vs merger vs keep_separate is a judgement call.
    """
    dead = _dead_tickers(df)
    still_trading = set(df["ticker"].unique()) - dead

    orphaned = delist_events[
        delist_events["ticker"].isin(dead) & (delist_events["sit"] == "ATIVO")
    ][["ticker", "cnpj"]]
    candidates = delist_events[delist_events["ticker"].isin(still_trading)][["ticker", "cnpj"]]

    merged = orphaned.merge(candidates, on="cnpj", suffixes=("_old", "_new"))
    return merged.drop_duplicates().reset_index(drop=True)


def load_terminal_events(path=None) -> pd.DataFrame | None:
    """None when terminal_events.parquet doesn't exist; callers treat that as "none known"."""
    if path is None:
        path = TERMINAL_EVENTS_PATH
    return pd.read_parquet(path) if path.exists() else None


def main():
    df = pd.read_parquet(OUTPUT_PATH, columns=["ticker", "trade_date", "adj_close"])
    delist_events = (
        pd.read_parquet(DELIST_EVENTS_PATH) if DELIST_EVENTS_PATH.exists()
        else build_delist_events()
    )

    events = build_terminal_events(df, delist_events)
    events = apply_manual_overrides(df, events)
    events.to_parquet(TERMINAL_EVENTS_PATH, index=False)
    n_failure = int((events["event_type"] == "failure").sum())
    n_acquired = int((events["event_type"] == "acquired").sum())
    print(f"terminal_events: {len(events)} dead tickers resolved "
          f"({n_failure} failure, {n_acquired} acquired) -> {TERMINAL_EVENTS_PATH}")

    candidates = find_rename_candidates(df, delist_events)
    if len(candidates):
        print(f"\n{len(candidates)} rename candidate(s) -- NOT applied, hand-verify and "
              f"add to src/data_collection/br/ticker_continuity.json:")
        for _, row in candidates.iterrows():
            print(f"  {row['ticker_old']} -> {row['ticker_new']}  (cnpj {row['cnpj']})")


if __name__ == "__main__":
    main()
