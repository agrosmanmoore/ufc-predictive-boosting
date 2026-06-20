import numpy as np
import itertools
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.isotonic import IsotonicRegression
SEED = 67

def run_strategy(p, X, y_real, line="open", edge=0.0, overround_max=1.20, stake="flat", kelly_frac=0.25, min_prior_fights=0, mask=None):
    ip1 = X[f"f1_implied_prob_{line}"].to_numpy()
    ip2 = X[f"f2_implied_prob_{line}"].to_numpy()
    over = ip1 + ip2
    ok = np.isfinite(ip1) & np.isfinite(ip2) & (ip1 > 0) & (ip2 > 0) & (over >= 1.0) & (over <= overround_max)
    if min_prior_fights > 0 and "f1_total_fights_before" in X.columns:
        mp = np.minimum(X["f1_total_fights_before"].to_numpy(), X["f2_total_fights_before"].to_numpy())
        ok = ok & np.isfinite(mp) & (mp >= min_prior_fights)
    if mask is not None:
        ok = ok & mask
    dec1 = np.where(ip1 > 0, 1.0 / ip1, 0.0)
    dec2 = np.where(ip2 > 0, 1.0 / ip2, 0.0)
    p2 = 1.0 - p
    ev1 = p * dec1 - 1.0
    ev2 = p2 * dec2 - 1.0
    s1 = ok & (ev1 > edge) & (ev1 >= ev2)
    s2 = ok & (ev2 > edge) & (ev2 > ev1)
    placed = s1 | s2
    dec = np.where(s1, dec1, np.where(s2, dec2, np.nan))
    pmod = np.where(s1, p, np.where(s2, p2, np.nan))
    won = np.where(s1, y_real == 1, np.where(s2, y_real == 0, False))
    if stake == "flat":
        st = np.where(placed, 1.0, 0.0)
    else:
        b = np.where(placed, dec - 1.0, np.nan)
        f = np.where(placed, (pmod * b - (1.0 - pmod)) / b, 0.0)
        st = np.clip(f, 0.0, None) * kelly_frac
    placed = placed & (st > 1e-9)
    profit = np.where(placed, np.where(won, st * (dec - 1.0), -st), 0.0)
    return placed, st, profit

def summarize(placed, st, profit):
    n = int(placed.sum())
    staked = float(st[placed].sum())
    pnl = float(profit[placed].sum())
    roi = pnl / staked if staked > 0 else 0.0
    hit = float((profit[placed] > 0).sum()) / n if n > 0 else 0.0
    return n, staked, pnl, roi, hit

def max_drawdown(profit):
    eq = np.cumsum(profit)
    if len(eq) == 0:
        return 0.0
    return float(np.max(np.maximum.accumulate(eq) - eq))

def bootstrap_pnl(profit, placed, B=2000):
    pr = profit[placed]
    if len(pr) == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(SEED)
    s = pr[rng.integers(0, len(pr), size=(B, len(pr)))].sum(axis=1)
    return float(np.percentile(s, 2.5)), float(pr.sum()), float(np.percentile(s, 97.5))



def reliability(p, y, bins=10):
    p = np.asarray(p, float); y = np.asarray(y, float)
    mm = np.isfinite(p); p, y = p[mm], y[mm]
    e = np.linspace(0, 1, bins + 1)
    ix = np.clip(np.digitize(p, e) - 1, 0, bins - 1)
    xs, ys = [], []
    for b in range(bins):
        s = ix == b
        if s.sum() > 5:
            xs.append(p[s].mean()); ys.append(y[s].mean())
    return np.array(xs), np.array(ys)









GRID = list(itertools.product(["open", "close"], [0.0, 0.02, 0.05, 0.10], [0, 5], ["flat", "kelly"]))
 
 
def search_strategies(p, X, y_real, mask):
    """Corre TODA la grilla sobre un tramo (mask) y devuelve una tabla con las
    metricas de cada estrategia. No elige nada: solo mide. Pensada para correr
    sobre SELECCION una sola vez; despues rankeas la tabla por el criterio que
    quieras sin volver a buscar. Incluye pnl, roi, drawdown, pnl/drawdown y un
    sharpe por apuesta (media/desvio de la ganancia por apuesta)."""
    rows = []
    for line, edge, mat, stake in GRID:
        placed, st, profit = run_strategy(p, X, y_real, line=line, edge=edge,
                                          stake=stake, min_prior_fights=mat, mask=mask)
        n, staked, pnl, roi, hit = summarize(placed, st, profit)
        dd = max_drawdown(profit)
        pr = profit[placed]
        sharpe = float(pr.mean() / pr.std()) if n > 1 and pr.std() > 0 else 0.0
        rows.append({
            "line": line, "edge": edge, "min_hist": mat, "stake": stake,
            "bets": n, "pnl": round(pnl, 2), "roi": round(roi, 4),
            "drawdown": round(dd, 2),
            "pnl_dd": round(pnl / dd, 3) if dd > 1e-9 else np.inf,  # ganancia por unidad de riesgo
            "sharpe": round(sharpe, 4),
        })
    return pd.DataFrame(rows)
 
 
# criterios de eleccion disponibles -> columna de la tabla por la que se rankea
CRITERIA = {
    "pnl": "pnl",        # plata total (premia volumen)
    "roi": "roi",        # eficiencia por unidad arriesgada (premia calidad de edge)
    "pnl_dd": "pnl_dd",  # ganancia por unidad de drawdown (ajustado por riesgo)
    "sharpe": "sharpe",  # media/desvio de la ganancia por apuesta
}
 
 
def select_best(sel, by="pnl", min_bets=30):
    """Filtra estrategias con pocas apuestas y devuelve la mejor segun el criterio `by`.
    El gate min_bets importa: roi y sharpe se inflan facil con muestras chicas, asi que
    para esos criterios conviene un gate mas alto. Devuelve la fila ganadora (Series)."""
    if by not in CRITERIA:
        raise ValueError(f"criterio desconocido: {by}. Validos: {list(CRITERIA)}")
    col = CRITERIA[by]
    elegibles = sel[sel["bets"] >= min_bets]
    if elegibles.empty:
        raise ValueError(f"ninguna estrategia supera el gate de {min_bets} apuestas")
    return elegibles.sort_values(col, ascending=False).iloc[0]
 
 
def evaluate_confirmation(best, p, X, y_real, mask, label="confirmacion"):
    """Evalua UNA estrategia ya fijada sobre el tramo de confirmacion: summary +
    bootstrap + veredicto. OJO: confirmacion se mira UNA sola vez, con la estrategia
    pre-comprometida (la del criterio que vas a reportar). NO la uses para comparar
    criterios entre si: para eso esta search_strategies sobre seleccion."""
    placed, st, profit = run_strategy(p, X, y_real, line=best.line, edge=float(best.edge),
                                      stake=best.stake, min_prior_fights=int(best.min_hist), mask=mask)
    n, staked, pnl, roi, hit = summarize(placed, st, profit)
    lo, mid, hi = bootstrap_pnl(profit, placed)
    veredicto = "SIGNIFICATIVO" if (lo > 0 or hi < 0) else "no distinguible de 0"
    res = {"line": best.line, "edge": float(best.edge), "min_hist": int(best.min_hist),
           "stake": best.stake, "bets": n, "pnl": round(pnl, 2), "roi": round(roi, 4),
           "drawdown": round(max_drawdown(profit), 2),
           "ic95_lo": round(lo, 2), "ic95_hi": round(hi, 2), "veredicto": veredicto}
    print(f"[{label}] estrategia: {best.line} edge {best.edge} min_hist {int(best.min_hist)} stake {best.stake}")
    print(f"[{label}] bets {n} pnl {pnl:.2f} roi {roi:.4f} drawdown {res['drawdown']:.1f}")
    print(f"[{label}] bootstrap IC95 pnl: [{lo:.2f}, {hi:.2f}] -> {veredicto}")
    return res







##### Grafico de la parte de apuestas ######


def plot_betting_analysis(best, p_test, Xte, y_real, cut, *,
                          segment="confirmation",
                          edges=(0.0, 0.02, 0.05, 0.10, 0.15),
                          diag_stake="flat",
                          market_col="f1_market_prob_close",
                          seed=0, title=None, show=True):
    """Grafica los 4 paneles del analisis de apuestas para UNA estrategia ya elegida.
 
    best     : fila que devuelve select_best (Series). Se lee por corchetes (robusto).
               De aca salen line/edge/stake/min_hist -> unica fuente de verdad.
    segment  : sobre que tramo se hace el bootstrap del panel 4 y el numero headline.
               "confirmation" -> idx >= cut  (reporte oficial; solo criterio comprometido)
               "selection"    -> idx <  cut  (explorar/comparar criterios sin tocar confirmacion)
    Devuelve (fig, result), con result = dict de metricas del tramo elegido.
    """
    # --- unica fuente de verdad: todo sale de `best` ---
    line = best["line"]
    edge = float(best["edge"])
    stake = best["stake"]
    min_hist = int(best["min_hist"])
 
    n_all = len(y_real)
    idx = np.arange(n_all)
    seg_mask = (idx >= cut) if segment == "confirmation" else (idx < cut)
 
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
 
    # 1) ROI vs edge GLOBAL (diagnostico, no depende de la estrategia elegida)
    #    marca con una linea vertical el edge de `best`, para ver donde cae en la curva
    for ln, color in [("open", "tab:green"), ("close", "tab:red")]:
        r = [summarize(*run_strategy(p_test, Xte, y_real, line=ln, edge=e, stake=diag_stake))[3]
             for e in edges]
        ax[0, 0].plot(edges, r, "o-", color=color, label=ln)
    ax[0, 0].axvline(edge, color="black", ls=":", lw=1, label=f"edge elegido ({edge})")
    ax[0, 0].axhline(0, color="gray", ls="--", lw=1)
    ax[0, 0].set_xlabel("edge minimo (EV)"); ax[0, 0].set_ylabel("ROI")
    ax[0, 0].set_title(f"ROI vs edge (global, {diag_stake})"); ax[0, 0].legend()
 
    # 2) calibracion: modelo sin odds vs mercado (cierre)
    mx, my = reliability(p_test, y_real)
    kx, ky = reliability(Xte[market_col].to_numpy(), y_real)
    ax[0, 1].plot([0, 1], [0, 1], "--", color="gray", label="perfecta")
    ax[0, 1].plot(mx, my, "o-", color="tab:blue", label="modelo sin odds")
    ax[0, 1].plot(kx, ky, "o-", color="tab:orange", label="mercado (cierre)")
    ax[0, 1].set_xlabel("prob predicha"); ax[0, 1].set_ylabel("frec real (gano f1)")
    ax[0, 1].set_title("Quien estima mejor a f1"); ax[0, 1].legend()
 
    # 3) capital de la estrategia elegida sobre TODO el test, con marca seleccion|confirmacion
    _, _, pr_full = run_strategy(p_test, Xte, y_real, line=line, edge=edge,
                                 stake=stake, min_prior_fights=min_hist)
    ax[1, 0].plot(np.cumsum(pr_full), color="tab:purple")
    ax[1, 0].axhline(0, color="gray", ls="--", lw=1)
    ax[1, 0].axvline(cut, color="black", ls=":", lw=1.2, label="seleccion | confirmacion")
    ax[1, 0].set_xlabel("pelea de test (cronologico)"); ax[1, 0].set_ylabel("ganancia acum (unidades)")
    ax[1, 0].set_title(f"Capital ({line} edge {edge} {stake} mh{min_hist})"); ax[1, 0].legend()
 
    # 4) bootstrap del pnl en el tramo elegido (segment)
    placed, st, profit = run_strategy(p_test, Xte, y_real, line=line, edge=edge,
                                      stake=stake, min_prior_fights=min_hist, mask=seg_mask)
    pr = profit[placed]
    result = {"segment": segment, "line": line, "edge": edge, "stake": stake,
              "min_hist": min_hist, "bets": int(placed.sum())}
    if len(pr) > 0:
        rng = np.random.default_rng(seed)
        s = pr[rng.integers(0, len(pr), size=(2000, len(pr)))].sum(axis=1)
        lo, hi = float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))
        ax[1, 1].hist(s, bins=40, color="tab:gray", alpha=0.8)
        ax[1, 1].axvline(0, color="red", ls="--", lw=1.5, label="cero")
        ax[1, 1].axvline(lo, color="black", ls=":", lw=1)
        ax[1, 1].axvline(hi, color="black", ls=":", lw=1, label="IC95")
        result.update({"pnl": round(float(pr.sum()), 2), "ic95_lo": round(lo, 2),
                       "ic95_hi": round(hi, 2),
                       "veredicto": "SIGNIFICATIVO" if (lo > 0 or hi < 0) else "no distinguible de 0"})
    else:
        result.update({"pnl": 0.0, "ic95_lo": 0.0, "ic95_hi": 0.0, "veredicto": "sin apuestas"})
    ax[1, 1].set_xlabel(f"PNL remuestreado ({segment})"); ax[1, 1].set_ylabel("frecuencia")
    ax[1, 1].set_title(f"Bootstrap PNL ({segment})"); ax[1, 1].legend()
 
    if title:
        fig.suptitle(title, fontsize=13, y=1.01)
    plt.tight_layout()
    if show:
        plt.show()
    return fig, result