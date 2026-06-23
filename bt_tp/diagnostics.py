import numpy as np
import pandas as pd

from .core import run_strategy, summarize, reliability
from .clv import bet_table, clv_prob_test, beat_close_test
from .baseline import baseline_vs_model

SEED = 67


def placebo_control(p_real, X, best, n_reps=200, mode="shuffle", seed=SEED):
    # control negativo: corre el mismo pipeline (bet_table + baseline_vs_model) con
    # predicciones SIN informacion y mide el lift global de beat_close. si el pipeline
    # generara lift positivo por construccion (artefacto del filtro de EV), el placebo
    # tambien daria lift > 0. lo esperable es que el placebo este centrado en 0 y que
    # el lift real quede afuera de esa distribucion nula.
    #   mode="shuffle": permuta las p reales (mantiene la distribucion marginal)
    #   mode="uniform": p ~ U(0,1)
    rng = np.random.default_rng(seed)
    p_real = np.asarray(p_real, float)
    lifts = np.empty(n_reps, float)
    for j in range(n_reps):
        if mode == "uniform":
            p = rng.random(len(p_real))
        else:
            p = p_real.copy()
            rng.shuffle(p)
        bets, _ = bet_table(p, X, line="open", edge=float(best["edge"]), stake=best["stake"],
                            min_prior_fights=int(best["min_hist"]))
        if len(bets) == 0:
            lifts[j] = np.nan
            continue
        base = baseline_vs_model(bets, X, min_prior_fights=int(best["min_hist"]))
        g = base[base["grupo"] == "global"].iloc[0]
        lifts[j] = g["lift_bc"]
    lifts = lifts[np.isfinite(lifts)]
    out = {"n_reps": len(lifts), "mode": mode,
           "null_mean": round(float(lifts.mean()), 4),
           "null_lo": round(float(np.percentile(lifts, 2.5)), 4),
           "null_hi": round(float(np.percentile(lifts, 97.5)), 4)}
    return out, lifts


def slippage_sweep(p, X, y_real, best, slippages=(0.0, 0.25, 0.5, 0.75, 1.0), seed=SEED):
    # barrido de slippage: cuanto del movimiento apertura->cierre puedo perder antes
    # de que el edge muera. slippage=0 es apertura pura, slippage=1 es solo el cierre.
    # mide pnl, roi y el lift de clv_prob en cada nivel. es el edge "ejecutable".
    rows = []
    for s in slippages:
        placed, st, profit = run_strategy(p, X, y_real, line=best["line"], edge=float(best["edge"]),
                                          stake=best["stake"], min_prior_fights=int(best["min_hist"]),
                                          slippage=s)
        n, staked, pnl, roi, hit = summarize(placed, st, profit)
        bets, _ = bet_table(p, X, line="open", edge=float(best["edge"]), stake=best["stake"],
                            min_prior_fights=int(best["min_hist"]), slippage=s)
        cp = clv_prob_test(bets, seed=seed)
        bc = beat_close_test(bets)
        rows.append({"slippage": s, "bets": n, "pnl": round(pnl, 2), "roi": round(roi, 4),
                     "clv_prob": cp["mean"], "clv_prob_sig": cp["sig"],
                     "beat_close": bc["rate"], "beat_close_sig5pct": bc["sig_5pct"]})
    return pd.DataFrame(rows)


def seed_stability(df, train_predict_fn, feats, best, walk_forward_predict, run_pnl, seeds=(11, 23, 67, 101, 202), n_blocks=5, boot="block", y_col="winner"):
    # reentrena el walk-forward con varias semillas y junta el veredicto del pnl.
    # si la conclusion depende de la semilla, no es robusta. caro: reentrena N veces.
    rows = []
    for sd in seeds:
        oos = walk_forward_predict(df, train_predict_fn, feats, n_blocks=n_blocks, seed=sd, verbose=False)
        res, _ = run_pnl(oos, best, y_col=y_col, boot=boot, label=f"seed {sd}")
        rows.append({"seed": sd, "bets": res["bets"], "pnl": res["pnl"], "roi": res["roi"],
                     "ic95_lo": res["ic95_lo"], "ic95_hi": res["ic95_hi"], "veredicto": res["veredicto"]})
    return pd.DataFrame(rows)


def oos_calibration(oos, y_col="winner", bins=10):
    # la validez del EV depende de que las probabilidades sigan calibradas fuera de
    # muestra. devuelve los puntos de reliability de p_oos vs el resultado real.
    return reliability(oos["p_oos"].to_numpy(), oos[y_col].to_numpy(), bins=bins)
