import itertools
import numpy as np
import pandas as pd

from .core import run_strategy, summarize, max_drawdown
from .bootstrap import bootstrap_iid, bootstrap_block, verdict

SEED = 67

GRID = list(itertools.product(["open", "close"], [0.0, 0.02, 0.05, 0.10], [0, 5], ["flat", "kelly"]))

CRITERIA = {
    "pnl": "pnl",
    "roi": "roi",
    "pnl_dd": "pnl_dd",
    "sharpe": "sharpe",
}


def search_strategies(p, X, y_real, mask=None, slippage=0.0):
    # corre toda la grilla sobre un tramo (mask) y devuelve la tabla de metricas.
    # no elige nada: solo mide. pensada para correr sobre seleccion una sola vez.
    rows = []
    for line, edge, mat, stake in GRID:
        placed, st, profit = run_strategy(p, X, y_real, line=line, edge=edge, stake=stake,
                                          min_prior_fights=mat, slippage=slippage, mask=mask)
        n, staked, pnl, roi, hit = summarize(placed, st, profit)
        dd = max_drawdown(profit)
        pr = profit[placed]
        sharpe = float(pr.mean() / pr.std()) if n > 1 and pr.std() > 0 else 0.0
        rows.append({
            "line": line, "edge": edge, "min_hist": mat, "stake": stake,
            "bets": n, "pnl": round(pnl, 2), "roi": round(roi, 4),
            "drawdown": round(dd, 2),
            "pnl_dd": round(pnl / dd, 3) if dd > 1e-9 else np.inf,
            "sharpe": round(sharpe, 4),
        })
    return pd.DataFrame(rows)


def select_best(sel, by="pnl", min_bets=30):
    # filtra estrategias con pocas apuestas y devuelve la mejor segun el criterio.
    # roi y sharpe se inflan con muestras chicas, por eso el gate min_bets importa.
    if by not in CRITERIA:
        raise ValueError(f"criterio desconocido: {by}. validos: {list(CRITERIA)}")
    col = CRITERIA[by]
    elegibles = sel[sel["bets"] >= min_bets]
    if elegibles.empty:
        raise ValueError(f"ninguna estrategia supera el gate de {min_bets} apuestas")
    return elegibles.sort_values(col, ascending=False).iloc[0]


def evaluate_confirmation(best, p, X, y_real, mask, label="confirmacion",
                          boot="iid", slippage=0.0):
    # evalua UNA estrategia ya fijada sobre el tramo de confirmacion.
    # boot: "iid" (original) o "block" (respeta estructura temporal, mas honesto).
    placed, st, profit = run_strategy(p, X, y_real, line=best.line, edge=float(best.edge),
                                      stake=best.stake, min_prior_fights=int(best.min_hist),
                                      slippage=slippage, mask=mask)
    n, staked, pnl, roi, hit = summarize(placed, st, profit)
    pr = profit[placed]
    if boot == "block":
        lo, mid, hi = bootstrap_block(pr)
    else:
        lo, mid, hi = bootstrap_iid(pr)
    res = {"line": best.line, "edge": float(best.edge), "min_hist": int(best.min_hist),
           "stake": best.stake, "boot": boot, "bets": n, "pnl": round(pnl, 2),
           "roi": round(roi, 4), "drawdown": round(max_drawdown(profit), 2),
           "ic95_lo": round(lo, 2), "ic95_hi": round(hi, 2), "veredicto": verdict(lo, hi)}
    print(f"[{label}] estrategia: {best.line} edge {best.edge} min_hist {int(best.min_hist)} stake {best.stake} (boot {boot})")
    print(f"[{label}] bets {n} pnl {pnl:.2f} roi {roi:.4f} drawdown {res['drawdown']:.1f}")
    print(f"[{label}] ic95 pnl: [{lo:.2f}, {hi:.2f}] -> {res['veredicto']}")
    return res
