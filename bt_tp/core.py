import numpy as np

SEED = 67


def _effective_implied(X, line, slippage):
    # devuelve las prob implicitas (con vig) del lado elegido, opcionalmente
    # mezcladas hacia el cierre para simular slippage de ejecucion.
    # slippage en [0,1]: 0 = consigo la apertura pura, 1 = solo consigo el cierre.
    # solo tiene sentido sobre line="open" (el cierre es el destino del movimiento).
    ip1 = X[f"f1_implied_prob_{line}"].to_numpy(dtype=float)
    ip2 = X[f"f2_implied_prob_{line}"].to_numpy(dtype=float)
    if slippage > 0.0 and line == "open":
        ip1c = X["f1_implied_prob_close"].to_numpy(dtype=float)
        ip2c = X["f2_implied_prob_close"].to_numpy(dtype=float)
        ip1 = (1.0 - slippage) * ip1 + slippage * ip1c
        ip2 = (1.0 - slippage) * ip2 + slippage * ip2c
    return ip1, ip2


def run_strategy(p, X, y_real, line="open", edge=0.0, overround_max=1.20,
                 stake="flat", kelly_frac=0.25, min_prior_fights=0,
                 slippage=0.0, mask=None):
    # p: prob calibrada de que gana f1 (modelo sin odds)
    # X: features (incluye columnas de odds usadas solo como payout/referencia)
    # devuelve (placed, st, profit) alineados con el orden de las filas de X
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


def reliability(p, y, bins=10):
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    mm = np.isfinite(p)
    p, y = p[mm], y[mm]
    e = np.linspace(0, 1, bins + 1)
    ix = np.clip(np.digitize(p, e) - 1, 0, bins - 1)
    xs, ys = [], []
    for b in range(bins):
        s = ix == b
        if s.sum() > 5:
            xs.append(p[s].mean())
            ys.append(y[s].mean())
    return np.array(xs), np.array(ys)
