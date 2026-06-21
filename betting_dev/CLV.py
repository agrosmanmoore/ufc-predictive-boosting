# ---------------------------------------------------------------------------
# Idea: en vez de medir si GANASTE la apuesta (ruido enorme: un Bernoulli por
# pelea), medis si el PRECIO que conseguiste en la apertura era bueno segun el
# cierre de-viggeado (el estimador mas afilado y estable del mercado). Batir el
# cierre de forma consistente es la mejor evidencia de edge real, y se detecta
# con muchas menos apuestas que un PnL significativo.
#
# Metrica principal por apuesta:
#   clv_ev = q_close * dec_open - 1
#       q_close  : prob justa (de-viggeada) del lado apostado, AL CIERRE
#       dec_open : cuota decimal que bloqueaste al apostar en la APERTURA
#   -> es el EV de tu apuesta evaluado con la probabilidad del cierre. Si en
#      promedio es > 0 y significativo, tus precios de apertura eran sistematicamente
#      +EV contra la palabra final del mercado = tenes edge.
# Metricas de apoyo:
#   clv_prob   = q_close - q_open   (cuanto se movio la prob justa a tu favor)
#   beat_close = ip_open < ip_close (conseguiste mejor cuota que el cierre)
#
# Depende de tener en Xte las columnas (vienen de feature_engineering):
#   f{1,2}_implied_prob_{open,close}   (crudas, con vig)
#   f{1,2}_market_prob_{open,close}    (de-viggeadas, suman 1)
# y de p_test, sel_tbl, select_best (de m6_funciones.py).
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats  # para el test binomial (scipy >= 1.7, ya viene con sklearn)
 
 
def bet_table(p, X, line="open", edge=0.0, overround_max=1.20, stake="flat",
              kelly_frac=0.25, min_prior_fights=0, mask=None):
    """Reproduce la seleccion de run_strategy (misma logica, mismo orden) pero
    devuelve un DataFrame POR APUESTA con el lado elegido y las columnas de CLV.
    CLV solo tiene sentido apostando a la apertura (line='open'): el cierre es el juez.
    Se queda solo con apuestas que tienen datos de cierre finitos."""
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
    # mismo filtro de stake de Kelly que run_strategy, para contar las MISMAS apuestas
    if stake != "flat":
        dec = np.where(s1, dec1, np.where(s2, dec2, np.nan))
        pmod = np.where(s1, p, np.where(s2, p2, np.nan))
        b = np.where(placed, dec - 1.0, np.nan)
        f = np.where(placed, (pmod * b - (1.0 - pmod)) / b, 0.0)
        st = np.clip(f, 0.0, None) * kelly_frac
        placed = placed & (st > 1e-9)
 
    # columnas de cierre (crudas y de-viggeadas) y de apertura de-viggeada
    ip1c = X["f1_implied_prob_close"].to_numpy(); ip2c = X["f2_implied_prob_close"].to_numpy()
    q1o = X["f1_market_prob_open"].to_numpy();   q2o = X["f2_market_prob_open"].to_numpy()
    q1c = X["f1_market_prob_close"].to_numpy();   q2c = X["f2_market_prob_close"].to_numpy()
 
    # arma los vectores del lado apostado (donde s1 -> f1, donde s2 -> f2)
    ip_open  = np.where(s1, ip1, ip2)
    dec_open = np.where(s1, dec1, dec2)
    ip_close = np.where(s1, ip1c, ip2c)
    q_open   = np.where(s1, q1o, q2o)
    q_close  = np.where(s1, q1c, q2c)
    side     = np.where(s1, "f1", "f2")
 
    keep = placed & np.isfinite(ip_close) & (ip_close > 0) & np.isfinite(q_close) & np.isfinite(q_open)
    df = pd.DataFrame({
        "side": side[keep],
        "ip_open": ip_open[keep], "dec_open": dec_open[keep],
        "ip_close": ip_close[keep], "q_open": q_open[keep], "q_close": q_close[keep],
    })
    df["clv_ev"] = df["q_close"] * df["dec_open"] - 1.0   # EV al cierre de-viggeado (metrica principal)
    df["clv_prob"] = df["q_close"] - df["q_open"]         # movimiento de prob justa a favor
    df["beat_close"] = df["ip_open"] < df["ip_close"]     # mejor cuota que el cierre
    df["is_underdog"] = df["ip_open"] < 0.5               # apostaste a un underdog?
    return df, int(placed.sum())
 
 
def clv_summary(bets, B=4000, seed=0):
    """Resumen de CLV con test de significancia por bootstrap de la media de clv_ev.
    Si el IC95 de la media no cruza el cero -> el CLV es significativo."""
    n = len(bets)
    if n == 0:
        return {"n": 0, "clv_ev_mean": float("nan"), "ic95_lo": float("nan"),
                "ic95_hi": float("nan"), "sig": "sin apuestas",
                "beat_close_%": float("nan"), "clv_prob_mean": float("nan")}
    ev = bets["clv_ev"].to_numpy()
    rng = np.random.default_rng(seed)
    boot = ev[rng.integers(0, n, size=(B, n))].mean(axis=1)
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    return {
        "n": n,
        "clv_ev_mean": round(float(ev.mean()), 4),
        "ic95_lo": round(lo, 4), "ic95_hi": round(hi, 4),
        "sig": "SIGNIFICATIVO" if (lo > 0 or hi < 0) else "no distinguible de 0",
        "beat_close_%": round(100 * float(bets["beat_close"].mean()), 1),
        "clv_prob_mean": round(float(bets["clv_prob"].mean()), 4),
    }
 
 
def clv_breakdown(bets, by, seed=0):
    """clv_summary desagregado por una columna (ej 'side' o 'is_underdog')."""
    out = []
    for key, g in bets.groupby(by):
        row = {by: key}
        row.update(clv_summary(g, seed=seed))
        out.append(row)
    return pd.DataFrame(out)
 
 
def beat_close_test(bets):
    """Test binomial de beat_close contra 0.5 (azar = sin edge).
    beat_close = conseguiste mejor cuota en la apertura que la de cierre. Si la tasa
    supera 0.5 de forma significativa, el mercado se mueve hacia tus selecciones:
    senal de edge. Es robusto a outliers (a diferencia de la MEDIA de clv_ev, que las
    colas pesadas de los underdogs hacen ruidosa).
    Devuelve p two-sided (conservador) y p 'greater' (hipotesis direccional > 0.5)."""
    n = len(bets)
    if n == 0:
        return {"metric": "beat_close", "k": 0, "n": 0, "rate": float("nan"),
                "p_two_sided": float("nan"), "p_greater": float("nan"),
                "ci95": (float("nan"), float("nan")), "sig_5pct": False}
    k = int(bets["beat_close"].sum())
    bt = stats.binomtest(k, n, 0.5)                      # two-sided por defecto
    ci = bt.proportion_ci(confidence_level=0.95)         # IC de la proporcion
    p_greater = stats.binomtest(k, n, 0.5, alternative="greater").pvalue
    return {
        "metric": "beat_close", "k": k, "n": n, "rate": round(k / n, 4),
        "p_two_sided": float(f"{bt.pvalue:.2e}"),
        "p_greater": float(f"{p_greater:.2e}"),
        "ci95": (round(ci.low, 4), round(ci.high, 4)),
        "sig_5pct": bool(bt.pvalue < 0.05),
    }
 
 
def clv_prob_test(bets, B=4000, seed=0):
    """Bootstrap de la media de clv_prob (movimiento de prob justa de-viggeada a favor).
    Mas estable que la media de clv_ev: clv_prob esta acotada en [-1, 1] y no tiene las
    colas pesadas que generan los underdogs grandes. Si el IC95 no cruza el cero, el
    movimiento medio del cierre a tu favor es significativo."""
    n = len(bets)
    if n == 0:
        return {"metric": "clv_prob", "n": 0, "mean": float("nan"),
                "ic95_lo": float("nan"), "ic95_hi": float("nan"), "sig": "sin apuestas"}
    x = bets["clv_prob"].to_numpy()
    rng = np.random.default_rng(seed)
    boot = x[rng.integers(0, n, size=(B, n))].mean(axis=1)
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    return {
        "metric": "clv_prob", "n": n, "mean": round(float(x.mean()), 4),
        "ic95_lo": round(lo, 4), "ic95_hi": round(hi, 4),
        "sig": "SIGNIFICATIVO" if (lo > 0 or hi < 0) else "no distinguible de 0",
    }
 
 
def plot_clv(bets, seed=0, title="Distribucion de CLV (apertura vs cierre)"):
    """Histograma del clv_ev por apuesta + linea en 0 y en la media, con el IC95
    de la media (bootstrap) marcado. Muestra la distribucion y el test a la vez."""
    s = clv_summary(bets, seed=seed)
    ev = bets["clv_ev"].to_numpy()
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
 
    # izq: distribucion del CLV por apuesta
    ax[0].hist(ev, bins=40, color="tab:gray", alpha=0.85)
    ax[0].axvline(0, color="red", ls="--", lw=1.5, label="cero")
    ax[0].axvline(s["clv_ev_mean"], color="tab:blue", ls="-", lw=2,
                  label=f"media {s['clv_ev_mean']:.3f}")
    ax[0].set_xlabel("CLV por apuesta (EV al cierre de-viggeado)")
    ax[0].set_ylabel("frecuencia"); ax[0].set_title("Distribucion de CLV"); ax[0].legend()
 
    # der: bootstrap de la MEDIA del CLV (el test de significancia)
    rng = np.random.default_rng(seed); n = len(ev)
    boot = ev[rng.integers(0, n, size=(4000, n))].mean(axis=1)
    ax[1].hist(boot, bins=40, color="tab:green", alpha=0.7)
    ax[1].axvline(0, color="red", ls="--", lw=1.5, label="cero")
    ax[1].axvline(s["ic95_lo"], color="black", ls=":", lw=1)
    ax[1].axvline(s["ic95_hi"], color="black", ls=":", lw=1, label="IC95")
    ax[1].set_xlabel("media de CLV remuestreada"); ax[1].set_ylabel("frecuencia")
    ax[1].set_title(f"Bootstrap de la media -> {s['sig']}"); ax[1].legend()
 
    fig.suptitle(title, fontsize=13, y=1.02)
    plt.tight_layout(); plt.show()
    return fig, s
 










def _universe(X, overround_max=1.20, min_prior_fights=0):
    """Peleas elegibles: pasan el filtro de overround y madurez pero SIN filtro de EV.
    Son todas las que el modelo *podria* apostar, independientemente de su prediccion."""
    ip1o = X["f1_implied_prob_open"].to_numpy()
    ip2o = X["f2_implied_prob_open"].to_numpy()
    ip1c = X["f1_implied_prob_close"].to_numpy()
    ip2c = X["f2_implied_prob_close"].to_numpy()
    q1o  = X["f1_market_prob_open"].to_numpy()
    q2o  = X["f2_market_prob_open"].to_numpy()
    q1c  = X["f1_market_prob_close"].to_numpy()
    q2c  = X["f2_market_prob_close"].to_numpy()
    over = ip1o + ip2o
    ok = (np.isfinite(ip1o) & np.isfinite(ip2o) & (ip1o > 0) & (ip2o > 0)
          & (over >= 1.0) & (over <= overround_max)
          & np.isfinite(ip1c) & np.isfinite(ip2c) & (ip1c > 0) & (ip2c > 0))
    if min_prior_fights > 0 and "f1_total_fights_before" in X.columns:
        mp = np.minimum(X["f1_total_fights_before"].to_numpy(),
                        X["f2_total_fights_before"].to_numpy())
        ok = ok & np.isfinite(mp) & (mp >= min_prior_fights)
    rows = []
    for i in np.where(ok)[0]:
        for side, ip_o, ip_c, q_o, q_c in [
            ("f1", ip1o[i], ip1c[i], q1o[i], q1c[i]),
            ("f2", ip2o[i], ip2c[i], q2o[i], q2c[i]),
        ]:
            rows.append({
                "side": side,
                "ip_open": ip_o, "ip_close": ip_c,
                "q_open": q_o, "q_close": q_c,
                "is_underdog": ip_o < 0.5,
                "beat_close": bool(ip_o < ip_c),   # cuota apertura > cuota cierre
                "clv_prob": q_c - q_o,
            })
    return pd.DataFrame(rows)
 
 
def _binomial_lift_test(k1, n1, k2, n2):
    """Compara dos proporciones (modelo vs baseline) con test chi2 de independencia.
    Devuelve p-valor y si es significativo al 5%."""
    if n1 == 0 or n2 == 0:
        return float("nan"), False
    tabla = np.array([[k1, n1 - k1], [k2, n2 - k2]])
    _, p, _, _ = stats.chi2_contingency(tabla, correction=False)
    return float(f"{p:.2e}"), bool(p < 0.05)
 
 
def baseline_vs_model(bets, X, overround_max=1.20, min_prior_fights=0, seed=0):
    """Compara beat_close y clv_prob del universo elegible vs las apuestas del modelo.
    `bets` es el DataFrame que devuelve bet_table (m6_clv.py).
    Devuelve una tabla con una fila por grupo (global / favorito / underdog)."""
    univ = _universe(X, overround_max=overround_max, min_prior_fights=min_prior_fights)
    rows = []
    for label, mask_u, mask_m in [
        ("global",   np.ones(len(univ), dtype=bool),  np.ones(len(bets), dtype=bool)),
        ("favorito", ~univ["is_underdog"],             ~bets["is_underdog"]),
        ("underdog",  univ["is_underdog"],              bets["is_underdog"]),
    ]:
        u = univ[mask_u]; m = bets[mask_m]
        k_u = int(u["beat_close"].sum()); n_u = len(u)
        k_m = int(m["beat_close"].sum()); n_m = len(m)
        bc_u = round(k_u / n_u, 4) if n_u > 0 else float("nan")
        bc_m = round(k_m / n_m, 4) if n_m > 0 else float("nan")
        lift  = round(bc_m - bc_u, 4) if n_u > 0 and n_m > 0 else float("nan")
        p_lift, sig = _binomial_lift_test(k_m, n_m, k_u, n_u)
 
        # clv_prob medio de cada grupo (bootstrap del lift)
        cp_u = float(u["clv_prob"].mean()) if n_u > 0 else float("nan")
        cp_m = float(m["clv_prob"].mean()) if n_m > 0 else float("nan")
        cp_lift = round(cp_m - cp_u, 4) if n_u > 0 and n_m > 0 else float("nan")
 
        rows.append({
            "grupo": label,
            "n_baseline": n_u, "bc_baseline": bc_u,
            "n_modelo":   n_m, "bc_modelo":   bc_m,
            "lift": lift, "p_lift": p_lift, "sig": "SÍ" if sig else "no",
            "cp_baseline": round(cp_u, 4), "cp_modelo": round(cp_m, 4),
            "cp_lift": cp_lift,
        })
    return pd.DataFrame(rows)
 
 
def print_verdict(res):
    """Imprime la tabla y el veredicto en lenguaje llano."""
    cols_show = ["grupo","n_baseline","bc_baseline","n_modelo","bc_modelo","lift","p_lift","sig"]
    print("=== beat_close: baseline vs modelo ===")
    print(res[cols_show].to_string(index=False))
    print("\n=== clv_prob medio: baseline vs modelo ===")
    cols_cp = ["grupo","cp_baseline","cp_modelo","cp_lift"]
    print(res[cols_cp].to_string(index=False))
    print("\n=== veredicto por grupo ===")
    for _, row in res.iterrows():
        g = row["grupo"]
        lift = row["lift"]
        sig  = row["sig"]
        bc_b = row["bc_baseline"]
        bc_m = row["bc_modelo"]
        if sig == "SÍ" and lift > 0:
            msg = (f"  [{g}] LIFT GENUINO: el modelo ({bc_m:.1%}) supera al baseline "
                   f"({bc_b:.1%}) por {lift*100:.1f}pp (p={row['p_lift']}) -> edge real del modelo")
        elif sig == "SÍ" and lift < 0:
            msg = (f"  [{g}] el modelo ({bc_m:.1%}) queda DEBAJO del baseline "
                   f"({bc_b:.1%}) (p={row['p_lift']}) -> seleccion peor que al azar")
        else:
            msg = (f"  [{g}] lift {lift*100:+.1f}pp (baseline {bc_b:.1%} vs modelo {bc_m:.1%}) "
                   f"-> no distinguible: el modelo no agrega ni quita vs baseline")
        print(msg)
 
 