import numpy as np
import pandas as pd

from .core import run_strategy, summarize, max_drawdown
from .bootstrap import bootstrap_iid, bootstrap_block, bootstrap_event, verdict
from .clv import bet_table, clv_summary, beat_close_test, clv_prob_test
from .baseline import baseline_vs_model

SEED = 67


def walk_forward_predict(df, train_predict_fn, feats, date_col="event_date",
                         n_blocks=5, seed=SEED, verbose=True):
    # backtest de ventana expansiva. parte el dataset ordenado por fecha en n_blocks.
    # para el bloque de prediccion k (1-indexado interno):
    #   val   = bloque k-1   (early stopping + calibracion)
    #   train = bloques 0..k-2
    #   pred  = bloque k     (out-of-sample puro, nunca visto)
    # para el primer bloque predecible (sin train propio) usa el bloque previo como
    # train y val a la vez (degenerado, se avisa). concatena todas las predicciones OOS:
    # cada pelea aparece una sola vez.
    #
    # train_predict_fn(train_df, val_df, pred_df, feats, seed) -> (p_pred, val_auc)
    #   la define el notebook para replicar exactamente tu setup (XGB + balance + isotonica).
    #
    # devuelve un DataFrame OOS (subset de df, mismo orden cronologico de prediccion)
    # con una columna extra "p_oos" (prob calibrada de que gana f1) y "wf_block".
    ds = df.sort_values(date_col).reset_index(drop=True)
    n = len(ds)
    bs = n // n_blocks
    cuts = [i * bs for i in range(n_blocks)] + [n]
    if verbose:
        print(f"total peleas: {n} | bloques: {n_blocks} | peleas/bloque: ~{bs}")
        for i in range(n_blocks):
            blk = ds.iloc[cuts[i]:cuts[i + 1]]
            print(f"  bloque {i}: {cuts[i]}-{cuts[i + 1] - 1} "
                  f"({str(blk[date_col].min())[:10]} a {str(blk[date_col].max())[:10]}) {len(blk)} peleas")
    pieces = []
    for k in range(1, n_blocks):
        pred_df = ds.iloc[cuts[k]:cuts[k + 1]].copy()
        if k == 1:
            train_df = ds.iloc[cuts[0]:cuts[1]].copy()
            val_df = train_df
            if verbose:
                print(f"  aviso: bloque {k} usa el bloque previo como train y val (poca historia)")
        else:
            val_df = ds.iloc[cuts[k - 1]:cuts[k]].copy()
            train_df = ds.iloc[cuts[0]:cuts[k - 1]].copy()
        p_pred, val_auc = train_predict_fn(train_df, val_df, pred_df, feats, seed)
        pred_df = pred_df.copy()
        pred_df["p_oos"] = np.asarray(p_pred, float)
        pred_df["wf_block"] = k
        pieces.append(pred_df)
        if verbose:
            print(f"  bloque {k} (pred): {len(pred_df)} peleas | val auc={val_auc:.4f}")
    oos = pd.concat(pieces, axis=0).reset_index(drop=True)
    if verbose:
        print(f"walk-forward: {len(oos)} peleas oos ({100 * len(oos) / n:.1f}% del dataset)")
    return oos


def date_mask(X_or_df, date_col, min_date=None, max_date=None):
    # mascara booleana por rango de fechas, para recortar eras viejas del backtest.
    d = pd.to_datetime(X_or_df[date_col])
    m = np.ones(len(d), dtype=bool)
    if min_date is not None:
        m = m & (d >= pd.to_datetime(min_date)).to_numpy()
    if max_date is not None:
        m = m & (d <= pd.to_datetime(max_date)).to_numpy()
    return m


def run_pnl(oos, best, y_col="winner", target_is_f1=True, boot="block",
            event_col=None, slippage=0.0, mask=None, label="walk-forward"):
    # corre la estrategia elegida sobre la serie oos y testea el pnl con el bootstrap pedido.
    p = oos["p_oos"].to_numpy()
    y_real = oos[y_col].to_numpy() if target_is_f1 else (1 - oos[y_col].to_numpy())
    placed, st, profit = run_strategy(p, oos, y_real, line=best["line"], edge=float(best["edge"]),
                                      stake=best["stake"], min_prior_fights=int(best["min_hist"]),
                                      slippage=slippage, mask=mask)
    n, staked, pnl, roi, hit = summarize(placed, st, profit)
    pr = profit[placed]
    if boot == "block":
        lo, mid, hi = bootstrap_block(pr)
    elif boot == "event" and event_col is not None:
        lo, mid, hi = bootstrap_event(pr, oos[event_col].to_numpy()[placed])
    else:
        lo, mid, hi = bootstrap_iid(pr)
    res = {"label": label, "boot": boot, "bets": n, "pnl": round(pnl, 2), "roi": round(roi, 4),
           "drawdown": round(max_drawdown(profit), 2), "ic95_lo": round(lo, 2),
           "ic95_hi": round(hi, 2), "veredicto": verdict(lo, hi)}
    print(f"[{label}] estrategia {best['line']} edge {best['edge']} {best['stake']} mh{int(best['min_hist'])} slip {slippage}")
    print(f"[{label}] bets {n} pnl {pnl:.2f} roi {roi:.4f} dd {res['drawdown']:.2f} | boot {boot} ic95 [{lo:.2f}, {hi:.2f}] -> {res['veredicto']}")
    return res, (placed, st, profit)


def pnl_by_block(oos, best, y_col="winner", target_is_f1=True, slippage=0.0):
    # pnl por bloque temporal, para ver si el edge es estable o concentrado en una era.
    rows = []
    for b in sorted(oos["wf_block"].unique()):
        m = (oos["wf_block"] == b).to_numpy()
        sub = oos[m]
        p = sub["p_oos"].to_numpy()
        y_real = sub[y_col].to_numpy() if target_is_f1 else (1 - sub[y_col].to_numpy())
        placed, st, profit = run_strategy(p, sub, y_real, line=best["line"], edge=float(best["edge"]),
                                          stake=best["stake"], min_prior_fights=int(best["min_hist"]),
                                          slippage=slippage)
        n, staked, pnl, roi, hit = summarize(placed, st, profit)
        rows.append({"bloque": int(b), "peleas": len(sub), "bets": n,
                     "pnl": round(pnl, 2), "roi": round(roi, 4)})
    return pd.DataFrame(rows)


def run_clv(oos, best, y_col="winner", target_is_f1=True, slippage=0.0, mask=None, seed=SEED):
    # CLV completo sobre la serie oos: resumen, tests robustos y baseline vs modelo.
    p = oos["p_oos"].to_numpy()
    bets, n_placed = bet_table(p, oos, line="open", edge=float(best["edge"]), stake=best["stake"],
                               min_prior_fights=int(best["min_hist"]), slippage=slippage, mask=mask)
    print(f"apuestas colocadas: {n_placed} | con datos de cierre: {len(bets)}")
    print("clv global:", clv_summary(bets, seed=seed))
    print("beat_close:", beat_close_test(bets))
    print("clv_prob:", clv_prob_test(bets, seed=seed))
    base = baseline_vs_model(bets, oos, min_prior_fights=int(best["min_hist"]), mask=mask, seed=seed)
    return bets, base
