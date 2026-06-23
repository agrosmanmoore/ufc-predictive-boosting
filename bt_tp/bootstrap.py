import numpy as np

SEED = 67


def bootstrap_iid(profit_placed, B=2000, seed=SEED):
    # remuestrea apuestas de forma independiente. asume que cada apuesta es iid.
    # es el bootstrap original: optimista si hay estructura temporal o por evento.
    x = np.asarray(profit_placed, float)
    if len(x) == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    s = x[rng.integers(0, len(x), size=(B, len(x)))].sum(axis=1)
    return float(np.percentile(s, 2.5)), float(x.sum()), float(np.percentile(s, 97.5))


def bootstrap_block(profit_placed, block_len=None, B=2000, seed=SEED):
    # moving-block bootstrap circular: remuestrea tramos contiguos en vez de
    # apuestas sueltas, asi conserva la autocorrelacion temporal de las ganancias.
    # block_len por defecto ~ n**(1/3) (regla habitual). respeta el orden cronologico
    # de profit_placed (las apuestas vienen ordenadas por fecha).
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
    return float(np.percentile(sums, 2.5)), float(x.sum()), float(np.percentile(sums, 97.5))


def bootstrap_event(profit_placed, event_ids, B=2000, seed=SEED):
    # remuestrea EVENTOS enteros (cards), no apuestas. dos peleas de la misma
    # noche comparten contexto (mismo dia, mismo mercado), asi que tratarlas como
    # independientes subestima la varianza. event_ids alineado con profit_placed.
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
    # bootstrap de la MEDIA de un vector (clv_prob, clv_ev, lifts).
    # devuelve (media, ic_lo, ic_hi).
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boot = x[rng.integers(0, n, size=(B, n))].mean(axis=1)
    return float(x.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def verdict(lo, hi):
    return "significativo" if (lo > 0 or hi < 0) else "no distinguible de 0"
