import numpy as np
import pandas as pd
from scipy import stats

from .core import _effective_implied
from .bootstrap import bootstrap_mean, verdict

SEED = 67


def bet_table(p, X, line="open", edge=0.0, overround_max=1.20, stake="flat",
              kelly_frac=0.25, min_prior_fights=0, slippage=0.0, mask=None):
    # reproduce la seleccion de run_strategy pero devuelve un DataFrame POR APUESTA
    # con el lado elegido y las columnas de CLV. solo tiene sentido con line="open".
    ip1, ip2 = _effective_implied(X, line, slippage)
    over = ip1 + ip2
    ok = np.isfinite(ip1) & np.isfinite(ip2) & (ip1 > 0) & (ip2 > 0) & (over >= 1.0) & (over <= overround_max)
    if min_prior_fights > 0 and "f1_total_fights_before" in X.columns:
        mp = np.minimum(X["f1_total_fights_before"].to_numpy(), X["f2_total_fights_before"].to_numpy())
        ok = ok & np.isfinite(mp) & (mp >= min_prior_fights)
    if mask is not None:
        ok = ok & np.asarray(mask, dtype=bool)
    dec1 = np.where(ip1 > 0, 1.0 / ip1, 0.0)
    dec2 = np.where(ip2 > 0, 1.0 / ip2, 0.0)
    p2 = 1.0 - p
    ev1 = p * dec1 - 1.0
    ev2 = p2 * dec2 - 1.0
    s1 = ok & (ev1 > edge) & (ev1 >= ev2)
    s2 = ok & (ev2 > edge) & (ev2 > ev1)
    placed = s1 | s2
    if stake != "flat":
        dec = np.where(s1, dec1, np.where(s2, dec2, np.nan))
        pmod = np.where(s1, p, np.where(s2, p2, np.nan))
        b = np.where(placed, dec - 1.0, np.nan)
        f = np.where(placed, (pmod * b - (1.0 - pmod)) / b, 0.0)
        st = np.clip(f, 0.0, None) * kelly_frac
        placed = placed & (st > 1e-9)
    ip1c = X["f1_implied_prob_close"].to_numpy()
    ip2c = X["f2_implied_prob_close"].to_numpy()
    q1o = X["f1_market_prob_open"].to_numpy()
    q2o = X["f2_market_prob_open"].to_numpy()
    q1c = X["f1_market_prob_close"].to_numpy()
    q2c = X["f2_market_prob_close"].to_numpy()
    ip_open = np.where(s1, ip1, ip2)
    dec_open = np.where(s1, dec1, dec2)
    ip_close = np.where(s1, ip1c, ip2c)
    q_open = np.where(s1, q1o, q2o)
    q_close = np.where(s1, q1c, q2c)
    side = np.where(s1, "f1", "f2")
    keep = placed & np.isfinite(ip_close) & (ip_close > 0) & np.isfinite(q_close) & np.isfinite(q_open)
    df = pd.DataFrame({
        "side": side[keep],
        "ip_open": ip_open[keep], "dec_open": dec_open[keep],
        "ip_close": ip_close[keep], "q_open": q_open[keep], "q_close": q_close[keep],
    })
    df["clv_ev"] = df["q_close"] * df["dec_open"] - 1.0
    df["clv_prob"] = df["q_close"] - df["q_open"]
    df["beat_close"] = df["ip_open"] < df["ip_close"]
    df["is_underdog"] = df["ip_open"] < 0.5
    return df, int(placed.sum())


def clv_summary(bets, seed=SEED):
    # resumen de CLV con test de significancia por bootstrap de la media de clv_ev.
    n = len(bets)
    if n == 0:
        return {"n": 0, "clv_ev_mean": float("nan"), "ic95_lo": float("nan"),
                "ic95_hi": float("nan"), "sig": "sin apuestas",
                "beat_close_pct": float("nan"), "clv_prob_mean": float("nan")}
    m, lo, hi = bootstrap_mean(bets["clv_ev"].to_numpy(), seed=seed)
    return {
        "n": n,
        "clv_ev_mean": round(m, 4),
        "ic95_lo": round(lo, 4), "ic95_hi": round(hi, 4),
        "sig": verdict(lo, hi),
        "beat_close_pct": round(100 * float(bets["beat_close"].mean()), 1),
        "clv_prob_mean": round(float(bets["clv_prob"].mean()), 4),
    }


def clv_breakdown(bets, by, seed=SEED):
    out = []
    for key, g in bets.groupby(by):
        row = {by: key}
        row.update(clv_summary(g, seed=seed))
        out.append(row)
    return pd.DataFrame(out)


def beat_close_test(bets):
    # test binomial de beat_close contra 0.5 (azar). robusto a outliers.
    # devuelve p two-sided (conservador) y p direccional (greater).
    n = len(bets)
    if n == 0:
        return {"metric": "beat_close", "k": 0, "n": 0, "rate": float("nan"),
                "p_two_sided": float("nan"), "p_greater": float("nan"),
                "ci95": (float("nan"), float("nan")), "sig_5pct": False}
    k = int(bets["beat_close"].sum())
    bt = stats.binomtest(k, n, 0.5)
    ci = bt.proportion_ci(confidence_level=0.95)
    p_greater = stats.binomtest(k, n, 0.5, alternative="greater").pvalue
    return {
        "metric": "beat_close", "k": k, "n": n, "rate": round(k / n, 4),
        "p_two_sided": float(f"{bt.pvalue:.2e}"),
        "p_greater": float(f"{p_greater:.2e}"),
        "ci95": (round(ci.low, 4), round(ci.high, 4)),
        "sig_5pct": bool(bt.pvalue < 0.05),
    }


def clv_prob_test(bets, seed=SEED):
    # bootstrap de la media de clv_prob (movimiento de prob justa a favor).
    # mas estable que clv_ev: acotada en [-1,1], sin las colas de los underdogs.
    n = len(bets)
    if n == 0:
        return {"metric": "clv_prob", "n": 0, "mean": float("nan"),
                "ic95_lo": float("nan"), "ic95_hi": float("nan"), "sig": "sin apuestas"}
    m, lo, hi = bootstrap_mean(bets["clv_prob"].to_numpy(), seed=seed)
    return {
        "metric": "clv_prob", "n": n, "mean": round(m, 4),
        "ic95_lo": round(lo, 4), "ic95_hi": round(hi, 4), "sig": verdict(lo, hi),
    }
