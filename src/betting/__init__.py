# betting/
# analisis de valor para apuestas de ufc. el modelo predice P(gana f1) SIN ver odds;
# las odds se usan solo afuera como payout y como referencia de mercado para detectar valor.
# todo vive en un solo modulo, ordenado por como se lee el analisis: seleccion -> bootstrap ->
# eleccion de estrategia -> clv -> baseline -> walk-forward -> robustez -> graficos.
#
# se llama "betting" (carpeta) y no "apuestas.py" (como en la version anterior, de proposito):
# se verifico que no hay un paquete "betting" de pypi instalado en el entorno del proyecto,
# asi que no hay colision de import.

import itertools
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import accuracy_score, roc_auc_score

# walk_forward_predict/date_mask son mecanica generica de backtest temporal (no especifica
# de apuestas) y viven en evaluation.py; se reusan aca para construir las predicciones OOS.
from evaluation import walk_forward_predict, date_mask

SEED = 67



# seleccion de apuestas y metricas base

def _effective_implied(X, line, slippage):
    """Probabilidades implicitas (con vig) del lado elegido de cada pelea.

    Opcionalmente las mezcla hacia el cierre para simular slippage de ejecucion.
    Solo tiene sentido con line="open" (el cierre es el destino del movimiento).

    Args:
        X: DataFrame con las columnas de odds (f1/f2_implied_prob_open/close).
        line: "open" o "close" -- que cuota de referencia usar.
        slippage: en [0, 1]. 0 = se consigue la apertura pura, 1 = solo se consigue
            el cierre; valores intermedios mezclan linealmente apertura y cierre.

    Returns:
        (ip1, ip2): arrays numpy con la probabilidad implicita de f1 y f2.
    """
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
    """Aplica una estrategia de apuestas fila por fila y calcula el resultado de cada una.

    Filtra por overround, madurez y mascara opcional, elige el lado con mejor EV por
    encima del edge minimo, y dimensiona el stake (flat o kelly fraccional).

    Args:
        p: array con la probabilidad calibrada de que gane f1 (modelo, sin odds).
        X: DataFrame con las features, incluidas las columnas de odds (payout/referencia).
        y_real: array con el resultado real (1 si gano f1).
        line: "open" o "close" -- cuota sobre la que se calcula el EV.
        edge: EV minimo requerido para colocar la apuesta.
        overround_max: overround maximo tolerado del mercado (filtra lineas raras).
        stake: "flat" (1 unidad fija) o "kelly" (kelly fraccional).
        kelly_frac: fraccion de kelly a usar cuando stake="kelly".
        min_prior_fights: peleas previas minimas de AMBOS peleadores para poder apostar
            (filtro de madurez; se ignora si "f1_total_fights_before" no esta en X).
        slippage: ver `_effective_implied`.
        mask: array booleano opcional para restringir sobre que filas se puede apostar.

    Returns:
        (placed, st, profit): arrays alineados con las filas de X -- si se aposto,
        el stake usado, y la ganancia/perdida de esa apuesta.
    """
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
    """Resume el resultado de una tanda de apuestas.

    Args:
        placed: array booleano, si se aposto en cada fila.
        st: array con el stake usado en cada fila.
        profit: array con la ganancia/perdida de cada fila.

    Returns:
        (n, staked, pnl, roi, hit): cantidad de apuestas, total apostado, ganancia
        neta, ROI (pnl/staked) y hit rate (fraccion de apuestas ganadoras).
    """
    n = int(placed.sum())
    staked = float(st[placed].sum())
    pnl = float(profit[placed].sum())
    roi = pnl / staked if staked > 0 else 0.0
    hit = float((profit[placed] > 0).sum()) / n if n > 0 else 0.0
    return n, staked, pnl, roi, hit


def max_drawdown(profit):
    """Maxima caida de la curva de capital acumulado (pico a valle).

    Args:
        profit: array con la ganancia/perdida de cada apuesta, en orden cronologico.

    Returns:
        El drawdown maximo, en las mismas unidades que profit.
    """
    eq = np.cumsum(profit)
    if len(eq) == 0:
        return 0.0
    return float(np.max(np.maximum.accumulate(eq) - eq))


def reliability(p, y, bins=10):
    """Puntos de un reliability diagram: probabilidad predicha media vs frecuencia real, por bin.

    Args:
        p: array con las probabilidades predichas.
        y: array con el resultado real (0/1).
        bins: cantidad de bins de ancho fijo sobre [0, 1].

    Returns:
        (xs, ys): arrays con la confianza media y la frecuencia real de cada bin que
        junto mas de 5 observaciones (los demas se descartan por ruido).
    """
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


# tests de significancia por remuestreo (bootstrap)

def bootstrap_iid(profit_placed, B=2000, seed=SEED):
    """IC95 del PnL total via bootstrap iid (remuestrea apuestas de forma independiente).

    Es el bootstrap mas simple: asume que cada apuesta es independiente, lo que es
    optimista si hay estructura temporal o por evento (ver `bootstrap_block`/`bootstrap_event`).

    Args:
        profit_placed: array con el profit de las apuestas colocadas (ya filtradas).
        B: cantidad de remuestreos.
        seed: semilla del generador aleatorio.

    Returns:
        (ic95_lo, pnl_total, ic95_hi).
    """
    x = np.asarray(profit_placed, float)
    if len(x) == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    s = x[rng.integers(0, len(x), size=(B, len(x)))].sum(axis=1)
    return float(np.percentile(s, 2.5)), float(x.sum()), float(np.percentile(s, 97.5))


def bootstrap_block(profit_placed, block_len=None, B=2000, seed=SEED, ci=95):
    """IC del PnL total via moving-block bootstrap circular.

    Remuestrea tramos contiguos en vez de apuestas sueltas, asi conserva la
    autocorrelacion temporal de las ganancias (mas honesto que `bootstrap_iid`
    cuando las apuestas vienen ordenadas por fecha, que es el caso de este proyecto).

    Args:
        profit_placed: array con el profit de las apuestas colocadas, en orden cronologico.
        block_len: largo del bloque; por defecto ~ n**(1/3) (regla habitual).
        B: cantidad de remuestreos.
        seed: semilla del generador aleatorio.
        ci: nivel de confianza del intervalo devuelto (95 -> percentiles 2.5/97.5).

    Returns:
        (ic_lo, pnl_total, ic_hi).
    """
    x = np.asarray(profit_placed, float)
    n = len(x)
    if n == 0:
        return 0.0, 0.0, 0.0
    if block_len is None:
        block_len = max(1, int(round(n ** (1.0 / 3.0))))
    block_len = min(block_len, n)
    n_blocks = int(np.ceil(n / block_len))
    rng = np.random.default_rng(seed)
    xc = np.concatenate([x, x[:block_len]])  # padding circular
    sums = np.empty(B, float)
    for j in range(B):
        starts = rng.integers(0, n, size=n_blocks)
        idx = (starts[:, None] + np.arange(block_len)[None, :]).ravel()[:n]
        sums[j] = xc[idx].sum()
    lo_pct, hi_pct = (100 - ci) / 2, 100 - (100 - ci) / 2
    return float(np.percentile(sums, lo_pct)), float(x.sum()), float(np.percentile(sums, hi_pct))


def bootstrap_event(profit_placed, event_ids, B=2000, seed=SEED):
    """IC95 del PnL total via bootstrap por evento (remuestrea eventos/cards enteros).

    Dos peleas de la misma noche comparten contexto (mismo dia, mismo mercado), asi
    que tratarlas como independientes subestima la varianza; este bootstrap remuestrea
    eventos completos en vez de apuestas sueltas.

    Args:
        profit_placed: array con el profit de las apuestas colocadas.
        event_ids: array alineado con profit_placed, con el id de evento de cada apuesta.
        B: cantidad de remuestreos.
        seed: semilla del generador aleatorio.

    Returns:
        (ic95_lo, pnl_total, ic95_hi).
    """
    x = np.asarray(profit_placed, float)
    ev = np.asarray(event_ids)
    if len(x) == 0:
        return 0.0, 0.0, 0.0
    uniq = np.unique(ev)
    groups = [x[ev == u] for u in uniq]
    g = len(groups)
    rng = np.random.default_rng(seed)
    sums = np.empty(B, float)
    for j in range(B):
        pick = rng.integers(0, g, size=g)
        sums[j] = sum(groups[k].sum() for k in pick)
    return float(np.percentile(sums, 2.5)), float(x.sum()), float(np.percentile(sums, 97.5))


def bootstrap_mean(x, B=4000, seed=SEED):
    """Bootstrap iid de la MEDIA de un vector (clv_prob, clv_ev, lifts, etc.).

    Args:
        x: array de valores (los NaN se descartan).
        B: cantidad de remuestreos.
        seed: semilla del generador aleatorio.

    Returns:
        (media, ic95_lo, ic95_hi).
    """
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boot = x[rng.integers(0, n, size=(B, n))].mean(axis=1)
    return float(x.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def verdict(lo, hi):
    """Traduce un intervalo de confianza en un veredicto de significancia legible.

    Args:
        lo: extremo inferior del IC.
        hi: extremo superior del IC.

    Returns:
        "significativo" si el IC no cruza el cero, "no distinguible de 0" si lo cruza.
    """
    return "significativo" if (lo > 0 or hi < 0) else "no distinguible de 0"


# busqueda y eleccion honesta de estrategia

GRID = list(itertools.product(["open", "close"], [0.0, 0.02, 0.05, 0.10], [0, 5], ["flat", "kelly"]))

CRITERIA = {
    "pnl": "pnl",
    "roi": "roi",
    "pnl_dd": "pnl_dd",
    "sharpe": "sharpe",
}


def search_strategies(p, X, y_real, mask=None, slippage=0.0):
    """Corre toda la grilla de estrategias (`GRID`) sobre un tramo y mide cada una.

    No elige nada, solo mide: pensada para correr sobre el tramo de seleccion una
    sola vez (`select_best` hace la eleccion despues, sobre esta tabla).

    Args:
        p: array con la probabilidad calibrada de que gane f1.
        X: DataFrame con las features y columnas de odds.
        y_real: array con el resultado real (1 si gano f1).
        mask: array booleano opcional para restringir el tramo evaluado (ej. seleccion).
        slippage: ver `_effective_implied`.

    Returns:
        DataFrame con una fila por combinacion de (line, edge, min_hist, stake) y sus
        metricas (bets, pnl, roi, drawdown, pnl_dd, sharpe).
    """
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
    """Elige la mejor fila de una tabla de `search_strategies` segun un criterio, con un gate de tamano de muestra.

    Args:
        sel: DataFrame devuelto por `search_strategies`.
        by: criterio de ranking, una clave de `CRITERIA` ("pnl", "roi", "pnl_dd", "sharpe").
        min_bets: cantidad minima de apuestas para que una estrategia sea elegible
            (roi y sharpe se inflan con muestras chicas, por eso el gate importa).

    Returns:
        La fila (pandas Series) de la estrategia elegida.

    Raises:
        ValueError: si `by` no es un criterio valido, o si ninguna estrategia supera el gate.
    """
    if by not in CRITERIA:
        raise ValueError(f"criterio desconocido: {by}. validos: {list(CRITERIA)}")
    col = CRITERIA[by]
    elegibles = sel[sel["bets"] >= min_bets]
    if elegibles.empty:
        raise ValueError(f"ninguna estrategia supera el gate de {min_bets} apuestas")
    return elegibles.sort_values(col, ascending=False).iloc[0]


def evaluate_confirmation(best, p, X, y_real, mask, label="confirmacion",
                          boot="iid", slippage=0.0):
    """Evalua UNA estrategia ya fijada sobre un tramo de confirmacion, con IC del PnL.

    Args:
        best: fila con los parametros de la estrategia (line, edge, stake, min_hist),
            tal como la devuelve `select_best`.
        p: array con la probabilidad calibrada de que gane f1.
        X: DataFrame con las features y columnas de odds.
        y_real: array con el resultado real (1 si gano f1).
        mask: array booleano que marca el tramo de confirmacion.
        label: etiqueta para los prints de progreso.
        boot: "iid" (bootstrap original) o "block" (respeta estructura temporal, mas honesto).
        slippage: ver `_effective_implied`.

    Returns:
        Dict con la estrategia, sus metricas (bets, pnl, roi, drawdown) y el IC95 del
        PnL con su veredicto de significancia.
    """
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


# closing line value: el detector fino de edge

def bet_table(p, X, line="open", edge=0.0, overround_max=1.20, stake="flat",
              kelly_frac=0.25, min_prior_fights=0, slippage=0.0, mask=None):
    """Reproduce la seleccion de `run_strategy` pero devuelve un DataFrame por apuesta con las columnas de CLV.

    Solo tiene sentido con line="open" (compara la apertura contra el cierre real).

    Args:
        p: array con la probabilidad calibrada de que gane f1.
        X: DataFrame con las features y columnas de odds (open y close).
        line: cuota de referencia para elegir el lado (ver `run_strategy`).
        edge: EV minimo requerido para colocar la apuesta.
        overround_max: overround maximo tolerado del mercado.
        stake: "flat" o "kelly" -- solo afecta que apuestas quedan filtradas por
            stake > 0, la columna de stake en si no se calcula aca.
        kelly_frac: fraccion de kelly a usar cuando stake="kelly".
        min_prior_fights: peleas previas minimas de ambos peleadores (filtro de madurez).
        slippage: ver `_effective_implied`.
        mask: array booleano opcional para restringir sobre que filas se puede apostar.

    Returns:
        (df, n_placed): DataFrame con una fila por apuesta colocada que ademas tiene
        datos de cierre (side, ip_open/close, dec_open, q_open/close, clv_ev, clv_prob,
        beat_close, is_underdog), y la cantidad total de apuestas colocadas (incluidas
        las que se descartan del DataFrame por no tener datos de cierre).
    """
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
    """Resumen de CLV de una tabla de apuestas, con test de significancia por bootstrap de la media de clv_ev.

    Args:
        bets: DataFrame de apuestas devuelto por `bet_table` (necesita las columnas
            clv_ev, clv_prob, beat_close).
        seed: semilla del bootstrap.

    Returns:
        Dict con n, clv_ev_mean, su IC95 y veredicto de significancia, ademas de
        beat_close_pct y clv_prob_mean como contexto.
    """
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


def beat_close_test(bets):
    """Test binomial de la tasa de `beat_close` contra 0.5 (azar). Robusto a outliers.

    Args:
        bets: DataFrame de apuestas devuelto por `bet_table` (necesita la columna beat_close).

    Returns:
        Dict con k (aciertos), n, rate, p-valor two-sided (conservador) y direccional
        (greater), IC95 de la proporcion, y si es significativo al 5%.
    """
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
    """Bootstrap de la media de `clv_prob` (movimiento de la probabilidad justa a favor).

    Mas estable que `clv_summary`/clv_ev: clv_prob esta acotada en [-1, 1] y no tiene
    las colas largas que generan los underdogs en unidades de cuota.

    Args:
        bets: DataFrame de apuestas devuelto por `bet_table` (necesita la columna clv_prob).
        seed: semilla del bootstrap.

    Returns:
        Dict con n, mean, IC95 y veredicto de significancia.
    """
    n = len(bets)
    if n == 0:
        return {"metric": "clv_prob", "n": 0, "mean": float("nan"),
                "ic95_lo": float("nan"), "ic95_hi": float("nan"), "sig": "sin apuestas"}
    m, lo, hi = bootstrap_mean(bets["clv_prob"].to_numpy(), seed=seed)
    return {
        "metric": "clv_prob", "n": n, "mean": round(m, 4),
        "ic95_lo": round(lo, 4), "ic95_hi": round(hi, 4), "sig": verdict(lo, hi),
    }


# comparacion contra el baseline del mercado

def universe(X, overround_max=1.20, min_prior_fights=0, mask=None):
    """Universo de peleas elegibles para apostar, SIN el filtro de EV.

    Son todas las peleas (y ambos lados) que pasan overround y madurez, sin importar
    lo que haya predicho el modelo -- el baseline contra el que se mide el lift real
    del modelo en `baseline_vs_model`.

    Args:
        X: DataFrame con las features y columnas de odds (open y close).
        overround_max: overround maximo tolerado del mercado.
        min_prior_fights: peleas previas minimas de ambos peleadores (filtro de madurez).
        mask: array booleano opcional para restringir el universo.

    Returns:
        DataFrame con una fila por lado (f1 y f2) de cada pelea elegible, con sus
        columnas de precio y clv_prob/beat_close respecto al cierre real.
    """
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
    """Compara dos proporciones con un test chi2 (cae a Fisher exacto si la tabla es degenerada).

    Args:
        k1: aciertos del grupo 1.
        n1: tamano del grupo 1.
        k2: aciertos del grupo 2.
        n2: tamano del grupo 2.

    Returns:
        (p_valor, es_significativo_al_5pct). (nan, False) si algun grupo esta vacio.
    """
    if n1 == 0 or n2 == 0:
        return float("nan"), False
    tabla = np.array([[k1, n1 - k1], [k2, n2 - k2]])
    try:
        _, p, _, _ = stats.chi2_contingency(tabla, correction=False)
    except ValueError:
        _, p = stats.fisher_exact(tabla)
    return float(f"{p:.2e}"), bool(p < 0.05)


def _bootstrap_lift(model_vals, base_vals, B=4000, seed=SEED):
    """Bootstrap del lift (media_modelo - media_baseline) entre dos muestras, con IC95.

    Remuestrea cada muestra por separado (no pareado), da un IC del lift en vez de
    solo un p-valor.

    Args:
        model_vals: array de valores del grupo "modelo".
        base_vals: array de valores del grupo "baseline".
        B: cantidad de remuestreos.
        seed: semilla del generador aleatorio.

    Returns:
        (lift, ic95_lo, ic95_hi). (nan, nan, nan) si alguna muestra esta vacia.
    """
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
    """Compara beat_close y clv_prob del universo elegible completo contra las apuestas del modelo.

    El edge real del modelo es el LIFT sobre el baseline (universo), no el numero
    absoluto de beat_close/clv_prob de las apuestas solas. Incluye tanto el lift
    global como el desglosado por favorito/underdog.

    Args:
        bets: DataFrame de apuestas devuelto por `bet_table`.
        X: DataFrame con las features y columnas de odds, usado para construir el universo.
        overround_max: overround maximo tolerado del mercado.
        min_prior_fights: peleas previas minimas de ambos peleadores (filtro de madurez).
        mask: array booleano opcional para restringir el universo.
        seed: semilla del bootstrap del lift de clv_prob.

    Returns:
        DataFrame con una fila por grupo ("global", "favorito", "underdog") y las
        columnas de tamano/tasa de baseline y modelo, el lift de beat_close con su
        p-valor (chi2), y el lift de clv_prob con su IC95 (bootstrap).
    """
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
    """Imprime en formato legible el resultado de `baseline_vs_model`.

    Args:
        res: DataFrame devuelto por `baseline_vs_model`.
    """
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


# backtest temporal de ventana expansiva (run_pnl/pnl_by_block/etc. consumen las
# predicciones OOS que produce evaluation.walk_forward_predict, importado mas arriba)

def run_pnl(oos, best, y_col="winner", target_is_f1=True, boot="block",
            event_col=None, slippage=0.0, mask=None, label="walk-forward"):
    """Corre una estrategia ya elegida sobre una serie de predicciones OOS y testea el PnL con bootstrap.

    Args:
        oos: DataFrame con las predicciones out-of-sample (necesita "p_oos" y las
            columnas de odds/target).
        best: dict o fila con los parametros de la estrategia (line, edge, stake, min_hist).
        y_col: columna de `oos` con el resultado real.
        target_is_f1: si True, `y_col` ya es "gano f1"; si False, se invierte (1 - y).
        boot: "block" (respeta estructura temporal), "event" (requiere `event_col`) o "iid".
        event_col: columna de `oos` con el id de evento, solo se usa si boot="event".
        slippage: ver `_effective_implied`.
        mask: array booleano opcional para restringir sobre que filas se puede apostar.
        label: etiqueta para los prints de progreso y para el campo "label" del resultado.

    Returns:
        (res, (placed, st, profit)): `res` es un dict con bets, pnl, roi, drawdown,
        IC95 del PnL y veredicto de significancia; la segunda tupla son los arrays
        crudos de `run_strategy`, por si el llamador los necesita.
    """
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
    """PnL de una estrategia desglosado por bloque de walk-forward, para ver si el edge es estable.

    Args:
        oos: DataFrame con las predicciones out-of-sample (necesita "wf_block" y "p_oos").
        best: dict o fila con los parametros de la estrategia (line, edge, stake, min_hist).
        y_col: columna de `oos` con el resultado real.
        target_is_f1: si True, `y_col` ya es "gano f1"; si False, se invierte (1 - y).
        slippage: ver `_effective_implied`.

    Returns:
        DataFrame con una fila por bloque (peleas, bets, pnl, roi).
    """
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
    """CLV completo sobre una serie OOS: resumen, tests robustos y comparacion contra el baseline.

    Args:
        oos: DataFrame con las predicciones out-of-sample (necesita "p_oos" y columnas de odds).
        best: dict o fila con los parametros de la estrategia (line, edge, stake, min_hist).
        y_col: columna de `oos` con el resultado real (no se usa directamente aca, se
            pasa para mantener la misma firma que otras funciones del modulo).
        target_is_f1: no usado en esta funcion (ver nota de y_col).
        slippage: ver `_effective_implied`.
        mask: array booleano opcional para restringir sobre que filas se puede apostar.
        seed: semilla de los bootstrap internos.

    Returns:
        (bets, base): la tabla de apuestas de `bet_table` y la comparacion contra el
        baseline de `baseline_vs_model`. Ademas imprime clv_summary/beat_close_test/clv_prob_test.
    """
    p = oos["p_oos"].to_numpy()
    bets, n_placed = bet_table(p, oos, line="open", edge=float(best["edge"]), stake=best["stake"],
                               min_prior_fights=int(best["min_hist"]), slippage=slippage, mask=mask)
    print(f"apuestas colocadas: {n_placed} | con datos de cierre: {len(bets)}")
    print("clv global:", clv_summary(bets, seed=seed))
    print("beat_close:", beat_close_test(bets))
    print("clv_prob:", clv_prob_test(bets, seed=seed))
    base = baseline_vs_model(bets, oos, min_prior_fights=int(best["min_hist"]), mask=mask, seed=seed)
    return bets, base


# veredicto sobre el test reservado (usado por final_evaluation.ipynb, Seccion 2b): la
# unica pasada de apuestas sobre holdout, con la estrategia ya congelada en betting.ipynb.
# separado de run_clv porque aca las 2 metricas son primarias (fijadas de antemano, no
# diagnostico) y el resultado se empaqueta para viajar a las conclusiones (Seccion 5).

def run_test_holdout(test_bet, best, y_col="fighter_1_won"):
    """Unica pasada de apuestas sobre el test reservado, con la estrategia ya congelada.

    Mide las 2 metricas primarias fijadas de antemano (lift de clv_prob global y PnL
    con bootstrap por bloques) y junta el contexto (PnL a stake plano, lift por
    subgrupo favorito/underdog) para las conclusiones finales del proyecto.

    Args:
        test_bet: DataFrame de test ya con las odds pegadas (`add_odds_features`) y la
            columna "p_oos" calculada con el modelo + calibrador de produccion.
        best: dict o fila con los parametros de la estrategia congelada (line, edge,
            stake, min_hist).
        y_col: columna de `test_bet` con el resultado real.

    Returns:
        (bets_test, base_test, results): la tabla de apuestas, la comparacion contra
        el baseline, y un dict con el resumen empaquetado (n_peleas_test, n_apuestas,
        clv_prob_lift_global, pnl, pnl_flat, baseline_vs_model).
    """
    bets_test, n_placed = bet_table(
        test_bet["p_oos"].to_numpy(), test_bet, line="open",
        edge=float(best["edge"]), stake=best["stake"], min_prior_fights=int(best["min_hist"]),
    )
    base_test = baseline_vs_model(bets_test, test_bet, min_prior_fights=int(best["min_hist"]))
    lift_row = base_test[base_test["grupo"] == "global"].iloc[0]

    res_pnl_test, _ = run_pnl(test_bet, best, y_col=y_col, boot="block",
                              label="TEST (holdout, unica pasada)")
    res_pnl_flat, _ = run_pnl(test_bet, {**best, "stake": "flat"}, y_col=y_col,
                              boot="block", label="TEST PnL flat (chequeo)")

    results = {
        "n_peleas_test": int(len(test_bet)), "n_apuestas": int(n_placed),
        "clv_prob_lift_global": {"lift": float(lift_row["cp_lift"]),
                                 "ic95_lo": float(lift_row["cp_lift_lo"]),
                                 "ic95_hi": float(lift_row["cp_lift_hi"]),
                                 "sig": lift_row["sig_cp"]},
        "pnl": res_pnl_test, "pnl_flat": res_pnl_flat, "baseline_vs_model": base_test,
    }
    return bets_test, base_test, results


def holdout_verdict_table(results):
    """Tabla de las 2 metricas primarias del veredicto de test, fijadas de antemano (Seccion 2b).

    Args:
        results: dict devuelto por `run_test_holdout`.

    Returns:
        DataFrame indexado por metrica, con valor, IC95 y veredicto de significancia
        (una fila para el lift de clv_prob, otra para el PnL).
    """
    cl, pt = results["clv_prob_lift_global"], results["pnl"]
    rows = [
        {"metrica": "lift clv_prob (global, modelo vs baseline)", "valor": cl["lift"],
         "ic95_lo": cl["ic95_lo"], "ic95_hi": cl["ic95_hi"], "veredicto": cl["sig"]},
        {"metrica": "PnL (estrategia comprometida, boot block)", "valor": pt["pnl"],
         "ic95_lo": pt["ic95_lo"], "ic95_hi": pt["ic95_hi"], "veredicto": pt["veredicto"]},
    ]
    return pd.DataFrame(rows).set_index("metrica").round(4)


def holdout_stake_comparison(results):
    """PnL de test con la estrategia congelada (kelly) vs el chequeo a stake plano, lado a lado.

    Args:
        results: dict devuelto por `run_test_holdout`.

    Returns:
        DataFrame indexado por stake ("kelly", "flat") con bets, pnl, roi, drawdown,
        IC95 y veredicto.
    """
    cols = ["bets", "pnl", "roi", "drawdown", "ic95_lo", "ic95_hi", "veredicto"]
    rows = [
        {"stake": "kelly", **{c: results["pnl"][c] for c in cols}},
        {"stake": "flat", **{c: results["pnl_flat"][c] for c in cols}},
    ]
    return pd.DataFrame(rows).set_index("stake")


# comparacion entre arquitecturas de modelo (usado por betting_nuevo.ipynb, Seccion 8): aplica
# la MISMA estrategia congelada (elegida en la Seccion 2 con las probabilidades del modelo de
# produccion) a las probabilidades de cada arquitectura candidata sobre su propio walk-forward.
# la regla de apuesta y el universo de peleas quedan fijos, asi que la diferencia entre filas es
# atribuible a la arquitectura y no a que cada una eligio su propia estrategia.

def architecture_summary(oos, best, y_col="fighter_1_won", label=None):
    """Resumen de accuracy/AUC + PnL/CLV de una arquitectura, con la estrategia ya congelada.

    Args:
        oos: DataFrame con las predicciones out-of-sample de esa arquitectura
            (necesita "p_oos" y las columnas de odds/target).
        best: dict o fila con los parametros de la estrategia congelada (line, edge,
            stake, min_hist) -- la misma para todas las arquitecturas que se comparan.
        y_col: columna de `oos` con el resultado real.
        label: nombre de la arquitectura, para identificar la fila en la tabla comparativa.

    Returns:
        Dict con modelo, n_peleas, accuracy, roc_auc, apuestas, pnl, roi,
        pnl_veredicto, clv_prob_lift (y su significancia) y beat_close.
    """
    p = oos["p_oos"].to_numpy()
    y = oos[y_col].to_numpy()

    bets, n_placed = bet_table(p, oos, line="open", edge=float(best["edge"]), stake=best["stake"],
                               min_prior_fights=int(best["min_hist"]))
    base = baseline_vs_model(bets, oos, min_prior_fights=int(best["min_hist"]))
    lift_row = base[base["grupo"] == "global"].iloc[0]
    res_pnl, _ = run_pnl(oos, best, y_col=y_col, boot="block", label=label or "arquitectura")

    return {
        "modelo": label, "n_peleas": len(oos),
        "accuracy": round(accuracy_score(y, (p >= 0.5).astype(int)), 4),
        "roc_auc": round(roc_auc_score(y, p), 4),
        "apuestas": n_placed, "pnl": res_pnl["pnl"], "roi": res_pnl["roi"],
        "pnl_veredicto": res_pnl["veredicto"],
        "clv_prob_lift": lift_row["cp_lift"], "clv_prob_sig": lift_row["sig_cp"],
        "beat_close": lift_row["bc_modelo"],
    }


# controles de robustez (placebo, slippage, semillas)

def placebo_control(p_real, X, best, n_reps=200, mode="shuffle", seed=SEED):
    """Control negativo: corre el mismo pipeline (bet_table + baseline_vs_model) con predicciones sin informacion.

    Si el pipeline generara lift positivo por construccion (artefacto del filtro de
    EV), el placebo tambien daria lift > 0. Lo esperable es que el placebo este
    centrado en 0 y que el lift real quede afuera de esa distribucion nula.

    Args:
        p_real: array con las probabilidades reales del modelo.
        X: DataFrame con las features y columnas de odds.
        best: dict o fila con los parametros de la estrategia (line, edge, stake, min_hist).
        n_reps: cantidad de repeticiones del control.
        mode: "shuffle" (permuta las p reales, mantiene la distribucion marginal) o
            "uniform" (p ~ U(0,1)).
        seed: semilla del generador aleatorio.

    Returns:
        (out, lifts): `out` es un dict con n_reps, mode, y la media/IC95 de la
        distribucion nula del lift de beat_close; `lifts` es el array crudo de lifts.
    """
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
    """Barrido de slippage: mide cuanto del movimiento apertura->cierre se puede perder antes de que el edge muera.

    slippage=0 es apertura pura, slippage=1 es solo el cierre; mide pnl, roi y el
    lift de clv_prob en cada nivel -- es el edge "ejecutable" en la practica.

    Args:
        p: array con la probabilidad calibrada de que gane f1.
        X: DataFrame con las features y columnas de odds.
        y_real: array con el resultado real (1 si gano f1).
        best: dict o fila con los parametros de la estrategia (line, edge, stake, min_hist).
        slippages: niveles de slippage a barrer, cada uno en [0, 1].
        seed: semilla de los bootstrap internos (clv_prob_test).

    Returns:
        DataFrame con una fila por nivel de slippage (bets, pnl, roi, clv_prob y su
        significancia, beat_close y su significancia).
    """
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


def seed_stability(df, train_predict_fn, feats, best, walk_forward_predict, run_pnl,
                   seeds=(11, 23, 67, 101, 202), n_blocks=5, boot="block", y_col="winner"):
    """Reentrena el walk-forward con varias semillas y junta el veredicto del PnL de cada una.

    Si la conclusion depende de la semilla, no es robusta. Caro: reentrena N veces
    (una por semilla).

    Args:
        df: DataFrame de desarrollo (pre walk-forward), lo que espera `walk_forward_predict`.
        train_predict_fn: funcion de entrenamiento por bloque (ver `evaluation.walk_forward_predict`).
        feats: lista de columnas de features.
        best: dict o fila con los parametros de la estrategia (line, edge, stake, min_hist).
        walk_forward_predict: la funcion de `evaluation.py` (se pasa como parametro
            para no importarla dos veces / permitir mockearla).
        run_pnl: la funcion `run_pnl` de este modulo (idem, se pasa como parametro).
        seeds: semillas a probar.
        n_blocks: cantidad de bloques del walk-forward.
        boot: tipo de bootstrap para el IC del PnL (ver `run_pnl`).
        y_col: columna con el resultado real.

    Returns:
        DataFrame con una fila por semilla (bets, pnl, roi, IC95, veredicto).
    """
    rows = []
    for sd in seeds:
        oos = walk_forward_predict(df, train_predict_fn, feats, n_blocks=n_blocks, seed=sd, verbose=False)
        res, _ = run_pnl(oos, best, y_col=y_col, boot=boot, label=f"seed {sd}")
        rows.append({"seed": sd, "bets": res["bets"], "pnl": res["pnl"], "roi": res["roi"],
                     "ic95_lo": res["ic95_lo"], "ic95_hi": res["ic95_hi"], "veredicto": res["veredicto"]})
    return pd.DataFrame(rows)


def _run_one_seed(args):
    """Worker de una semilla para `seed_stability_par` (pensado para correr en un thread).

    Usa `bootstrap_block` (no lo reimplementa) para el IC del PnL, igual que `run_pnl`
    con boot="block".

    Args:
        args: tupla (df_wf, train_predict_fn, wf_feats, best, n_blocks, sd, ci, y_col)
            -- empaquetada asi para poder mandarla entera a `ThreadPoolExecutor.submit`.

    Returns:
        Dict con seed, bets, pnl, ic_lo, ic_hi y veredicto.
    """
    df_wf, train_predict_fn, wf_feats, best, n_blocks, sd, ci, y_col = args
    oos = walk_forward_predict(df_wf, train_predict_fn, wf_feats,
                               n_blocks=n_blocks, seed=sd, verbose=False)
    p = oos["p_oos"].to_numpy()
    y = oos[y_col].to_numpy()
    placed, st, profit = run_strategy(p, oos, y, line=best["line"], edge=float(best["edge"]),
                                      stake=best["stake"], min_prior_fights=int(best["min_hist"]))
    pr = profit[placed]
    if len(pr) == 0:
        return {"seed": sd, "bets": 0, "pnl": 0.0, "ic_lo": 0.0, "ic_hi": 0.0, "veredicto": "sin apuestas"}
    lo, mid, hi = bootstrap_block(pr, seed=SEED, ci=ci)
    return {"seed": sd, "bets": int(len(pr)), "pnl": round(mid, 2),
            "ic_lo": round(lo, 2), "ic_hi": round(hi, 2), "veredicto": verdict(lo, hi)}


def seed_stability_par(df_wf, train_predict_fn, wf_feats, best, seeds,
                       n_blocks=5, ci=95, max_workers=4, y_col="fighter_1_won"):
    """Version paralelizada (threads) de `seed_stability`: reentrena con varias semillas a la vez.

    Para datasets/modelos donde cada walk-forward tarda minutos, esto hace practico
    correr muchas mas semillas. Usa `bootstrap_block` para el IC, igual que el resto
    del modulo.

    Args:
        df_wf: DataFrame de desarrollo (pre walk-forward).
        train_predict_fn: funcion de entrenamiento por bloque.
        wf_feats: lista de columnas de features.
        best: dict o fila con los parametros de la estrategia (line, edge, stake, min_hist).
        seeds: iterable de semillas a probar.
        n_blocks: cantidad de bloques del walk-forward.
        ci: nivel de confianza del IC del PnL.
        max_workers: cantidad de threads en paralelo.
        y_col: columna con el resultado real.

    Returns:
        DataFrame con una fila por semilla (bets, pnl, IC, veredicto), ordenado por semilla.
    """
    args = [(df_wf, train_predict_fn, wf_feats, best, n_blocks, int(s), ci, y_col) for s in seeds]
    rows = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_run_one_seed, a): a[5] for a in args}
        for i, fut in enumerate(as_completed(futs), 1):
            rows.append(fut.result())
            print(f"  {i}/{len(seeds)} listas", end="\r")
    print()
    return pd.DataFrame(rows).sort_values("seed").reset_index(drop=True)


# graficos

def plot_betting_analysis(best, p_test, Xte, y_real, cut, segment="confirmation",
                          edges=(0.0, 0.02, 0.05, 0.10, 0.15), diag_stake="flat",
                          market_col="f1_market_prob_close", seed=0, title=None, show=True):
    """Figura de 4 paneles para una estrategia ya elegida: ROI vs edge, calibracion, capital y bootstrap del PnL.

    Args:
        best: dict o fila con los parametros de la estrategia elegida (line, edge,
            stake, min_hist) -- unica fuente de verdad de la figura.
        p_test: array con la probabilidad calibrada de que gane f1.
        Xte: DataFrame con las features y columnas de odds.
        y_real: array con el resultado real (1 si gano f1).
        cut: indice (posicion) donde termina seleccion y arranca confirmacion.
        segment: "confirmation" o "selection" -- que tramo resaltar en el histograma bootstrap.
        edges: valores de edge minimo a barrer en el panel de ROI vs edge.
        diag_stake: stake ("flat"/"kelly") a usar solo en el panel diagnostico de ROI vs edge.
        market_col: columna de `Xte` con la probabilidad de mercado, para el panel de calibracion.
        seed: semilla del bootstrap del panel de PnL.
        title: titulo opcional de la figura.
        show: si True, llama a `plt.show()`.

    Returns:
        (fig, result): la figura de matplotlib y un dict con el pnl/IC95/veredicto
        del segmento resaltado.
    """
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
    """Figura de 2 paneles: distribucion de clv_ev por apuesta y bootstrap de su media.

    Args:
        bets: DataFrame de apuestas devuelto por `bet_table` (necesita la columna clv_ev).
        seed: semilla del bootstrap.
        title: titulo de la figura.

    Returns:
        (fig, s): la figura de matplotlib y el dict de `clv_summary(bets, seed=seed)`.
    """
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
    """Figura de 2 paneles: PnL y clv_prob en funcion del slippage. Donde cruzan cero esta el limite ejecutable.

    Args:
        sweep: DataFrame devuelto por `slippage_sweep`.
        show: si True, llama a `plt.show()`.

    Returns:
        La figura de matplotlib.
    """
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
    # return fig


def plot_walkforward_lindo(oos, best, y_col="fighter_1_won", drop_block1=True,
                           titulo="Walk-forward: el modelo gana plata"):
    """Figura de 2 paneles para reportar el walk-forward de un vistazo: capital acumulado + PnL por bloque.

    Args:
        oos: DataFrame con las predicciones out-of-sample (necesita "p_oos" y "wf_block").
        best: dict o fila con los parametros de la estrategia (line, edge, stake, min_hist).
        y_col: columna de `oos` con el resultado real.
        drop_block1: si True, descarta el bloque 1 del walk-forward (degenerado, poca historia).
        titulo: titulo de la figura.
    """
    d = oos[oos["wf_block"] >= 2].reset_index(drop=True) if drop_block1 else oos.reset_index(drop=True)
    p = d["p_oos"].to_numpy()
    y = d[y_col].to_numpy()
    placed, st, profit = run_strategy(p, d, y, line=best["line"], edge=float(best["edge"]),
                                      stake=best["stake"], min_prior_fights=int(best["min_hist"]))
    capital = np.cumsum(profit)   # ganancia acumulada apuesta por apuesta

    tbl = pnl_by_block(d, best, y_col=y_col)

    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [2, 1]})

    # panel izquierdo: curva de capital
    ax[0].plot(capital, color="#6c5ce7", lw=2)
    ax[0].fill_between(range(len(capital)), capital, 0, color="#6c5ce7", alpha=0.12)
    ax[0].axhline(0, color="gray", ls="--", lw=1)
    ax[0].set_xlabel("apuesta (orden cronologico)")
    ax[0].set_ylabel("ganancia acumulada (unidades)")
    ax[0].set_title(f"Capital acumulado  (final: +{capital[-1]:.1f} u en {int(placed.sum())} apuestas)")
    ax[0].grid(alpha=0.25)

    # panel derecho: pnl por bloque, con el numero arriba de cada barra
    colores = ["#00b894" if v >= 0 else "#d63031" for v in tbl["pnl"]]
    barras = ax[1].bar(tbl["bloque"].astype(str), tbl["pnl"], color=colores, alpha=0.9)
    ax[1].axhline(0, color="gray", ls="--", lw=1)
    ax[1].bar_label(barras, fmt="%.1f", padding=3, fontsize=10)
    ax[1].set_xlabel("bloque temporal")
    ax[1].set_ylabel("ganancia (unidades)")
    ax[1].set_title("Ganancia por bloque")
    ax[1].grid(alpha=0.25, axis="y")

    fig.suptitle(titulo, fontsize=14, y=1.02)
    plt.tight_layout()
    plt.show()
    # return fig


def plot_placebo(real_lift, null_lifts, show=True):
    """Grafico que ubica el lift real contra la distribucion nula del control placebo.

    Args:
        real_lift: lift global de beat_close calculado con las predicciones reales.
        null_lifts: array de lifts de la distribucion nula, devuelto por `placebo_control`.
        show: si True, llama a `plt.show()`.
    """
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
    # return fig
