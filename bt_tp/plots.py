import numpy as np
import matplotlib.pyplot as plt

from .core import run_strategy, summarize, reliability
from .clv import clv_summary

SEED = 67


def plot_betting_analysis(best, p_test, Xte, y_real, cut, segment="confirmation",
                          edges=(0.0, 0.02, 0.05, 0.10, 0.15), diag_stake="flat",
                          market_col="f1_market_prob_close", seed=0, title=None, show=True):
    # cuatro paneles para una estrategia ya elegida. unica fuente de verdad: best.
    line = best["line"]
    edge = float(best["edge"])
    stake = best["stake"]
    min_hist = int(best["min_hist"])
    n_all = len(y_real)
    idx = np.arange(n_all)
    seg_mask = (idx >= cut) if segment == "confirmation" else (idx < cut)
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    for ln, color in [("open", "tab:green"), ("close", "tab:red")]:
        r = [summarize(*run_strategy(p_test, Xte, y_real, line=ln, edge=e, stake=diag_stake))[3] for e in edges]
        ax[0, 0].plot(edges, r, "o-", color=color, label=ln)
    ax[0, 0].axvline(edge, color="black", ls=":", lw=1, label=f"edge elegido ({edge})")
    ax[0, 0].axhline(0, color="gray", ls="--", lw=1)
    ax[0, 0].set_xlabel("edge minimo (ev)")
    ax[0, 0].set_ylabel("roi")
    ax[0, 0].set_title(f"roi vs edge (global, {diag_stake})")
    ax[0, 0].legend()
    mx, my = reliability(p_test, y_real)
    kx, ky = reliability(Xte[market_col].to_numpy(), y_real)
    ax[0, 1].plot([0, 1], [0, 1], "--", color="gray", label="perfecta")
    ax[0, 1].plot(mx, my, "o-", color="tab:blue", label="modelo sin odds")
    ax[0, 1].plot(kx, ky, "o-", color="tab:orange", label="mercado (cierre)")
    ax[0, 1].set_xlabel("prob predicha")
    ax[0, 1].set_ylabel("frec real (gano f1)")
    ax[0, 1].set_title("quien estima mejor a f1")
    ax[0, 1].legend()
    _, _, pr_full = run_strategy(p_test, Xte, y_real, line=line, edge=edge, stake=stake, min_prior_fights=min_hist)
    ax[1, 0].plot(np.cumsum(pr_full), color="tab:purple")
    ax[1, 0].axhline(0, color="gray", ls="--", lw=1)
    ax[1, 0].axvline(cut, color="black", ls=":", lw=1.2, label="seleccion | confirmacion")
    ax[1, 0].set_xlabel("pelea de test (cronologico)")
    ax[1, 0].set_ylabel("ganancia acum (unidades)")
    ax[1, 0].set_title(f"capital ({line} edge {edge} {stake} mh{min_hist})")
    ax[1, 0].legend()
    placed, st, profit = run_strategy(p_test, Xte, y_real, line=line, edge=edge, stake=stake,
                                      min_prior_fights=min_hist, mask=seg_mask)
    pr = profit[placed]
    result = {"segment": segment, "line": line, "edge": edge, "stake": stake, "min_hist": min_hist, "bets": int(placed.sum())}
    if len(pr) > 0:
        rng = np.random.default_rng(seed)
        s = pr[rng.integers(0, len(pr), size=(2000, len(pr)))].sum(axis=1)
        lo, hi = float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))
        ax[1, 1].hist(s, bins=40, color="tab:gray", alpha=0.8)
        ax[1, 1].axvline(0, color="red", ls="--", lw=1.5, label="cero")
        ax[1, 1].axvline(lo, color="black", ls=":", lw=1)
        ax[1, 1].axvline(hi, color="black", ls=":", lw=1, label="ic95")
        result.update({"pnl": round(float(pr.sum()), 2), "ic95_lo": round(lo, 2), "ic95_hi": round(hi, 2),
                       "veredicto": "significativo" if (lo > 0 or hi < 0) else "no distinguible de 0"})
    else:
        result.update({"pnl": 0.0, "ic95_lo": 0.0, "ic95_hi": 0.0, "veredicto": "sin apuestas"})
    ax[1, 1].set_xlabel(f"pnl remuestreado ({segment})")
    ax[1, 1].set_ylabel("frecuencia")
    ax[1, 1].set_title(f"bootstrap pnl ({segment})")
    ax[1, 1].legend()
    if title:
        fig.suptitle(title, fontsize=13, y=1.01)
    plt.tight_layout()
    if show:
        plt.show()
    return fig, result


def plot_clv(bets, seed=0, title="distribucion de clv (apertura vs cierre)"):
    s = clv_summary(bets, seed=seed)
    ev = bets["clv_ev"].to_numpy()
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].hist(ev, bins=40, color="tab:gray", alpha=0.85)
    ax[0].axvline(0, color="red", ls="--", lw=1.5, label="cero")
    ax[0].axvline(s["clv_ev_mean"], color="tab:blue", ls="-", lw=2, label=f"media {s['clv_ev_mean']:.3f}")
    ax[0].set_xlabel("clv por apuesta (ev al cierre de-viggeado)")
    ax[0].set_ylabel("frecuencia")
    ax[0].set_title("distribucion de clv")
    ax[0].legend()
    rng = np.random.default_rng(seed)
    n = len(ev)
    boot = ev[rng.integers(0, n, size=(4000, n))].mean(axis=1)
    ax[1].hist(boot, bins=40, color="tab:green", alpha=0.7)
    ax[1].axvline(0, color="red", ls="--", lw=1.5, label="cero")
    ax[1].axvline(s["ic95_lo"], color="black", ls=":", lw=1)
    ax[1].axvline(s["ic95_hi"], color="black", ls=":", lw=1, label="ic95")
    ax[1].set_xlabel("media de clv remuestreada")
    ax[1].set_ylabel("frecuencia")
    ax[1].set_title(f"bootstrap de la media -> {s['sig']}")
    ax[1].legend()
    fig.suptitle(title, fontsize=13, y=1.02)
    plt.tight_layout()
    plt.show()
    return fig, s


def plot_slippage_curve(sweep, show=True):
    # pnl y clv_prob en funcion del slippage. donde cruzan cero esta el limite ejecutable.
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].plot(sweep["slippage"], sweep["pnl"], "o-", color="tab:purple")
    ax[0].axhline(0, color="gray", ls="--", lw=1)
    ax[0].set_xlabel("slippage (fraccion del movimiento apertura->cierre)")
    ax[0].set_ylabel("pnl")
    ax[0].set_title("pnl vs slippage")
    ax[1].plot(sweep["slippage"], sweep["clv_prob"], "o-", color="tab:blue")
    ax[1].axhline(0, color="gray", ls="--", lw=1)
    ax[1].set_xlabel("slippage")
    ax[1].set_ylabel("clv_prob medio")
    ax[1].set_title("clv_prob vs slippage")
    plt.tight_layout()
    if show:
        plt.show()
    return fig


def plot_pnl_by_block(tbl, show=True):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(tbl["bloque"].astype(str), tbl["pnl"], color="tab:purple", alpha=0.8)
    ax.axhline(0, color="gray", ls="--", lw=1)
    ax.set_xlabel("bloque temporal")
    ax.set_ylabel("pnl")
    ax.set_title("pnl por bloque (estabilidad temporal del edge)")
    plt.tight_layout()
    if show:
        plt.show()
    return fig


def plot_placebo(real_lift, null_lifts, show=True):
    # ubica el lift real contra la distribucion nula del control placebo.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(null_lifts, bins=30, color="tab:gray", alpha=0.8, label="nulo (placebo)")
    ax.axvline(0, color="black", ls="--", lw=1)
    ax.axvline(real_lift, color="tab:red", lw=2, label=f"lift real ({real_lift:+.4f})")
    ax.set_xlabel("lift global de beat_close")
    ax.set_ylabel("frecuencia")
    ax.set_title("control placebo: lift real vs predicciones sin informacion")
    ax.legend()
    plt.tight_layout()
    if show:
        plt.show()
    return fig
