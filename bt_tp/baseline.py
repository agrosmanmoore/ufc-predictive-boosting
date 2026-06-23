import numpy as np
import pandas as pd
from scipy import stats

from .bootstrap import bootstrap_mean, verdict

SEED = 67


def universe(X, overround_max=1.20, min_prior_fights=0, mask=None):
    # peleas elegibles: pasan overround y madurez pero SIN filtro de EV.
    # son todas las que el modelo podria apostar, sin importar su prediccion.
    # devuelve una fila por lado (f1 y f2) de cada pelea elegible.
    ip1o = X["f1_implied_prob_open"].to_numpy()
    ip2o = X["f2_implied_prob_open"].to_numpy()
    ip1c = X["f1_implied_prob_close"].to_numpy()
    ip2c = X["f2_implied_prob_close"].to_numpy()
    q1o = X["f1_market_prob_open"].to_numpy()
    q2o = X["f2_market_prob_open"].to_numpy()
    q1c = X["f1_market_prob_close"].to_numpy()
    q2c = X["f2_market_prob_close"].to_numpy()
    over = ip1o + ip2o
    ok = (np.isfinite(ip1o) & np.isfinite(ip2o) & (ip1o > 0) & (ip2o > 0)
          & (over >= 1.0) & (over <= overround_max)
          & np.isfinite(ip1c) & np.isfinite(ip2c) & (ip1c > 0) & (ip2c > 0))
    if min_prior_fights > 0 and "f1_total_fights_before" in X.columns:
        mp = np.minimum(X["f1_total_fights_before"].to_numpy(), X["f2_total_fights_before"].to_numpy())
        ok = ok & np.isfinite(mp) & (mp >= min_prior_fights)
    if mask is not None:
        ok = ok & np.asarray(mask, dtype=bool)
    rows = []
    for i in np.where(ok)[0]:
        for side, ip_o, ip_c, q_o, q_c in [
            ("f1", ip1o[i], ip1c[i], q1o[i], q1c[i]),
            ("f2", ip2o[i], ip2c[i], q2o[i], q2c[i]),
        ]:
            rows.append({
                "side": side, "ip_open": ip_o, "ip_close": ip_c,
                "q_open": q_o, "q_close": q_c,
                "is_underdog": ip_o < 0.5,
                "beat_close": bool(ip_o < ip_c),
                "clv_prob": q_c - q_o,
            })
    return pd.DataFrame(rows)


def _chi2_two_props(k1, n1, k2, n2):
    # compara dos proporciones con chi2. si la tabla es degenerada (alguna celda en
    # cero o muestra vacia) chi2 no esta definido: cae a un test exacto de fisher.
    if n1 == 0 or n2 == 0:
        return float("nan"), False
    tabla = np.array([[k1, n1 - k1], [k2, n2 - k2]])
    try:
        _, p, _, _ = stats.chi2_contingency(tabla, correction=False)
    except ValueError:
        _, p = stats.fisher_exact(tabla)
    return float(f"{p:.2e}"), bool(p < 0.05)


def _bootstrap_lift(model_vals, base_vals, B=4000, seed=SEED):
    # bootstrap del lift (media_modelo - media_baseline) de clv_prob por subgrupo.
    # da un IC95 del lift, no solo un p-valor. resampleo independiente en cada grupo.
    m = np.asarray(model_vals, float)
    b = np.asarray(base_vals, float)
    m = m[np.isfinite(m)]
    b = b[np.isfinite(b)]
    if len(m) == 0 or len(b) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bm = m[rng.integers(0, len(m), size=(B, len(m)))].mean(axis=1)
    bb = b[rng.integers(0, len(b), size=(B, len(b)))].mean(axis=1)
    d = bm - bb
    return float(m.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def baseline_vs_model(bets, X, overround_max=1.20, min_prior_fights=0, mask=None, seed=SEED):
    # compara beat_close y clv_prob del universo elegible vs las apuestas del modelo.
    # el edge real del modelo es el LIFT sobre el baseline, no el numero absoluto.
    # incluye p-valor del lift de beat_close (chi2) e IC95 del lift de clv_prob (bootstrap).
    univ = universe(X, overround_max=overround_max, min_prior_fights=min_prior_fights, mask=mask)
    rows = []
    for label, mu, mm in [
        ("global", np.ones(len(univ), dtype=bool), np.ones(len(bets), dtype=bool)),
        ("favorito", ~univ["is_underdog"], ~bets["is_underdog"]),
        ("underdog", univ["is_underdog"], bets["is_underdog"]),
    ]:
        u = univ[mu]
        m = bets[mm]
        k_u = int(u["beat_close"].sum())
        n_u = len(u)
        k_m = int(m["beat_close"].sum())
        n_m = len(m)
        bc_u = round(k_u / n_u, 4) if n_u > 0 else float("nan")
        bc_m = round(k_m / n_m, 4) if n_m > 0 else float("nan")
        lift_bc = round(bc_m - bc_u, 4) if n_u > 0 and n_m > 0 else float("nan")
        p_lift, sig_bc = _chi2_two_props(k_m, n_m, k_u, n_u)
        cp_lift, cp_lo, cp_hi = _bootstrap_lift(m["clv_prob"].to_numpy(), u["clv_prob"].to_numpy(), seed=seed)
        rows.append({
            "grupo": label,
            "n_baseline": n_u, "bc_baseline": bc_u, "n_modelo": n_m, "bc_modelo": bc_m,
            "lift_bc": lift_bc, "p_lift_bc": p_lift, "sig_bc": "si" if sig_bc else "no",
            "cp_lift": round(cp_lift, 4), "cp_lift_lo": round(cp_lo, 4), "cp_lift_hi": round(cp_hi, 4),
            "sig_cp": verdict(cp_lo, cp_hi),
        })
    return pd.DataFrame(rows)


def print_verdict(res):
    print("lift de beat_close (modelo vs baseline)")
    cols = ["grupo", "n_baseline", "bc_baseline", "n_modelo", "bc_modelo", "lift_bc", "p_lift_bc", "sig_bc"]
    print(res[cols].to_string(index=False))
    print()
    print("lift de clv_prob con ic95 (bootstrap)")
    cols_cp = ["grupo", "cp_lift", "cp_lift_lo", "cp_lift_hi", "sig_cp"]
    print(res[cols_cp].to_string(index=False))
    print()
    print("veredicto por grupo")
    for _, row in res.iterrows():
        g = row["grupo"]
        if row["sig_bc"] == "si" and row["lift_bc"] > 0:
            print(f"  [{g}] lift genuino: modelo {row['bc_modelo']:.1%} vs baseline {row['bc_baseline']:.1%} "
                  f"(+{row['lift_bc']*100:.1f}pp, p={row['p_lift_bc']}), clv_prob lift {row['cp_lift']:+.4f} {row['sig_cp']}")
        elif row["sig_bc"] == "si" and row["lift_bc"] < 0:
            print(f"  [{g}] modelo {row['bc_modelo']:.1%} por debajo del baseline {row['bc_baseline']:.1%} "
                  f"(p={row['p_lift_bc']}) -> seleccion peor que el azar")
        else:
            print(f"  [{g}] lift {row['lift_bc']*100:+.1f}pp no distinguible: el modelo no agrega ni quita vs baseline")
