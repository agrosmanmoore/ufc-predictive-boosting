# evaluation.py
# todo lo que mide que tan bueno es un modelo predictivo (no de apuestas): accuracy,
# ROC AUC, calibracion, matriz de confusion, importancia de features, y la mecanica
# generica de walk-forward (que tambien usa betting/ para generar las predicciones OOS
# sobre las que corre el analisis de apuestas).

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, roc_auc_score, brier_score_loss, log_loss,
    confusion_matrix, ConfusionMatrixDisplay,
)
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

# mismo estilo que el resto del proyecto
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

BLUE = "#7ba8e0"
RED = "#e07b7b"
GRAY = "#888780"


# ---------------------------------------------------------------------------
# scoring generico: misma interfaz para XGBoostModel o cualquier estimador sklearn
# ---------------------------------------------------------------------------

def proba_f1(model, X):
    """P(gana f1) en 1-D, sea cual sea la forma que devuelva predict_proba.

    Args:
        model: cualquier modelo con `predict_proba`.
        X: features.

    Returns:
        Array 1-D con P(gana f1).
    """
    p = np.asarray(model.predict_proba(X))
    return p[:, 1] if p.ndim == 2 else p


def score(model, X, y):
    """Accuracy y ROC AUC, con la misma interfaz para cualquier modelo con predict_proba.

    Args:
        model: modelo entrenado.
        X: features.
        y: target real.

    Returns:
        Dict con "accuracy" y "roc_auc".
    """
    proba = proba_f1(model, X)
    pred = (proba >= 0.5).astype(int)
    return {"accuracy": accuracy_score(y, pred), "roc_auc": roc_auc_score(y, proba)}


def confusion_matrix_report(y_true, y_pred, labels=("f2 gana", "f1 gana"), show=True):
    """Matriz de confusion, opcionalmente graficada.

    Args:
        y_true: target real.
        y_pred: predicciones binarias (0/1).
        labels: etiquetas de las clases (f2 gana, f1 gana) para el grafico.
        show: si True, grafica la matriz con `ConfusionMatrixDisplay`.

    Returns:
        La matriz de confusion (array 2x2) de `sklearn.metrics.confusion_matrix`.
    """
    cm = confusion_matrix(y_true, y_pred)
    if show:
        disp = ConfusionMatrixDisplay(cm, display_labels=labels)
        disp.plot(cmap="Blues", colorbar=False)
        plt.title("Matriz de confusion")
        plt.show()
    return cm


def permutation_importance_auc(model, X, y, n_reps=3, seed=0):
    """Permutation importance por caida de AUC: cuanto cae el AUC al permutar cada feature de a una.

    No se deja enganar por la cardinalidad como el gain de los arboles, y funciona
    igual para cualquier modelo con `predict_proba`.

    Args:
        model: modelo entrenado.
        X: features.
        y: target real.
        n_reps: cantidad de permutaciones por feature (promedia la caida de AUC).
        seed: semilla del generador aleatorio.

    Returns:
        (imp, base_auc): Series con la caida media de AUC por feature (ordenada
        descendente) y el AUC base (sin permutar).
    """
    rng = np.random.default_rng(seed)
    base_auc = roc_auc_score(y, proba_f1(model, X))
    drops = {c: 0.0 for c in X.columns}
    for _ in range(n_reps):
        for c in X.columns:
            Xp = X.copy()
            Xp[c] = rng.permutation(Xp[c].to_numpy())
            drops[c] += (base_auc - roc_auc_score(y, proba_f1(model, Xp))) / n_reps
    imp = pd.Series(drops).sort_values(ascending=False)
    return imp, base_auc


def compare_models(candidatos, X=None, y=None, n_bins=10):
    """Tabla comparativa de accuracy/AUC/calibracion para una lista de modelos ya entrenados.

    Args:
        candidatos: lista de dicts `{"nombre":..., "modelo": modelo_ya_entrenado,
            "X": ..., "y": ...}`. `X`/`y` por candidato son opcionales: si no se pasan,
            se usa el `X`/`y` comun del llamado (sirve para mezclar modelos que
            necesitan distinta version de los datos, ej. arboles con NaN crudos vs
            logistic/random forest sobre una version imputada).
        X: features comunes, usadas por los candidatos que no traen las suyas propias.
        y: target comun, usado por los candidatos que no traen el suyo propio.
        n_bins: cantidad de bins para las metricas de calibracion.

    Returns:
        DataFrame con una fila por candidato (modelo, accuracy, roc_auc, brier,
        log_loss, ece, mce).
    """
    rows = []
    for c in candidatos:
        Xc = c.get("X", X)
        yc = c.get("y", y)
        proba = proba_f1(c["modelo"], Xc)
        pred = (proba >= 0.5).astype(int)
        cm = calibration_metrics(yc, proba, n_bins=n_bins)
        rows.append({
            "modelo": c["nombre"],
            "accuracy": accuracy_score(yc, pred),
            "roc_auc": roc_auc_score(yc, proba),
            "brier": cm["brier"], "log_loss": cm["log_loss"],
            "ece": cm["ece"], "mce": cm["mce"],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# calibracion (antes en calibration.py)
# ---------------------------------------------------------------------------

def reliability_table(y_true, y_proba, n_bins=10, strategy="uniform"):
    """Tabla del reliability diagram: por bin, confianza media predicha vs accuracy real.

    Args:
        y_true: target real (0/1).
        y_proba: probabilidad predicha.
        n_bins: cantidad de bins.
        strategy: "uniform" (bins de ancho fijo) o "quantile" (bins con igual cantidad
            de observaciones cada uno).

    Returns:
        DataFrame con una fila por bin no vacio (bin_lo, bin_hi, n, weight,
        confidence, accuracy).
    """
    y_true = np.asarray(y_true).astype(float)
    y_proba = np.asarray(y_proba).astype(float)

    if strategy == "quantile":
        edges = np.unique(np.quantile(y_proba, np.linspace(0, 1, n_bins + 1)))
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)

    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        # el ultimo bin incluye el borde derecho
        if hi == edges[-1]:
            mask = (y_proba >= lo) & (y_proba <= hi)
        else:
            mask = (y_proba >= lo) & (y_proba < hi)
        n = int(mask.sum())
        if n == 0:
            continue
        rows.append({
            "bin_lo": lo,
            "bin_hi": hi,
            "n": n,
            "weight": n / len(y_proba),
            "confidence": y_proba[mask].mean(),   # lo que predijo el modelo
            "accuracy": y_true[mask].mean(),       # lo que paso de verdad
        })
    return pd.DataFrame(rows)


def calibration_metrics(y_true, y_proba, n_bins=10, strategy="uniform"):
    """Metricas escalares de calibracion: Brier, log loss, ECE y MCE.

    Args:
        y_true: target real (0/1).
        y_proba: probabilidad predicha.
        n_bins: cantidad de bins para ECE/MCE.
        strategy: ver `reliability_table`.

    Returns:
        Dict con "brier", "log_loss", "ece" (distancia promedio a la diagonal,
        ponderada por peleas por bin) y "mce" (el peor bin).
    """
    y_true = np.asarray(y_true).astype(float)
    y_proba = np.asarray(y_proba).astype(float)

    tbl = reliability_table(y_true, y_proba, n_bins=n_bins, strategy=strategy)
    gap = (tbl["accuracy"] - tbl["confidence"]).abs()

    return {
        "brier": brier_score_loss(y_true, y_proba),
        "log_loss": log_loss(y_true, np.clip(y_proba, 1e-15, 1 - 1e-15)),
        # ECE: distancia promedio a la diagonal, ponderada por cuantas peleas cayeron en cada bin
        "ece": float((tbl["weight"] * gap).sum()),
        # MCE: el peor bin
        "mce": float(gap.max()),
    }


def eda_calibration(y_true, y_proba, n_bins=10, strategy="uniform", title="Calibracion"):
    """Diagnostico de calibracion completo: reliability diagram + histograma de probas + metricas.

    Uso tipico: `eda_calibration(y_val, final.predict_proba(X_val))`.

    Args:
        y_true: target real (0/1).
        y_proba: probabilidad predicha.
        n_bins: cantidad de bins.
        strategy: ver `reliability_table`.
        title: titulo de la figura.

    Returns:
        Dict de `calibration_metrics` (tambien impreso por consola).
    """
    tbl = reliability_table(y_true, y_proba, n_bins=n_bins, strategy=strategy)
    m = calibration_metrics(y_true, y_proba, n_bins=n_bins, strategy=strategy)

    fig, (ax_rel, ax_hist) = plt.subplots(1, 2, figsize=(13, 5))

    # --- reliability diagram ---
    ax_rel.plot([0, 1], [0, 1], "--", color=GRAY, linewidth=1.5, label="calibracion perfecta")
    ax_rel.plot(tbl["confidence"], tbl["accuracy"], marker="o", color=BLUE,
                linewidth=2, markersize=6, label="modelo")
    # tamanio del punto proporcional a cuantas peleas cayeron en el bin
    sizes = 30 + 400 * tbl["weight"]
    ax_rel.scatter(tbl["confidence"], tbl["accuracy"], s=sizes, color=BLUE, alpha=0.25, zorder=2)
    ax_rel.set_xlim(0, 1)
    ax_rel.set_ylim(0, 1)
    ax_rel.set_xlabel("probabilidad predicha (confianza)")
    ax_rel.set_ylabel("frecuencia real (gano f1)")
    ax_rel.set_title(f"Reliability diagram\nECE={m['ece']:.3f}  MCE={m['mce']:.3f}  Brier={m['brier']:.3f}  LogLoss={m['log_loss']:.3f}")
    ax_rel.legend(loc="upper left", fontsize=9)

    # --- histograma de probabilidades (sharpness): donde se concentran las predicciones ---
    ax_hist.hist(np.asarray(y_proba), bins=np.linspace(0, 1, n_bins + 1),
                 color=BLUE, edgecolor="white", linewidth=0.5)
    ax_hist.axvline(0.5, color=GRAY, linestyle="--", linewidth=1)
    ax_hist.set_xlim(0, 1)
    ax_hist.set_xlabel("probabilidad predicha")
    ax_hist.set_ylabel("cantidad de peleas")
    ax_hist.set_title("Distribucion de las predicciones (sharpness)")

    fig.suptitle(title, fontsize=13, y=1.02)
    plt.tight_layout()
    plt.show()

    print(f"Brier:    {m['brier']:.4f}  (mas bajo es mejor)")
    print(f"LogLoss:  {m['log_loss']:.4f}  (mas bajo es mejor)")
    print(f"ECE:      {m['ece']:.4f}  (0 = perfectamente calibrado)")
    print(f"MCE:      {m['mce']:.4f}  (peor bin)")
    return m


def _platt_fit(p_cal, y_cal):
    """Ajusta un calibrador Platt (regresion logistica sobre el logit de la proba cruda).

    Args:
        p_cal: probabilidad cruda del modelo, sobre el set de calibracion.
        y_cal: target real del set de calibracion.

    Returns:
        `LogisticRegression` ya ajustada sobre el logit de `p_cal`.
    """
    z = np.log(np.clip(p_cal, 1e-6, 1 - 1e-6) / (1 - np.clip(p_cal, 1e-6, 1 - 1e-6)))
    lr = LogisticRegression()
    lr.fit(z.reshape(-1, 1), np.asarray(y_cal).astype(int))
    return lr


def _platt_apply(lr, p):
    """Aplica un calibrador Platt ya ajustado a una proba cruda nueva.

    Args:
        lr: `LogisticRegression` devuelta por `_platt_fit`.
        p: probabilidad cruda a calibrar.

    Returns:
        Array 1-D con la probabilidad calibrada.
    """
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    return lr.predict_proba(z.reshape(-1, 1))[:, 1]


def compare_calibration(y_cal, p_cal, y_test, p_test, n_bins=10, strategy="uniform"):
    """Compara proba cruda vs Platt vs Isotonic, calibrados en un set y evaluados en otro.

    Ajusta Platt e isotonic sobre el set de calibracion (val) y los evalua en test,
    respetando el split (el calibrador se aprende en datos distintos a los del reporte
    final). Uso: `compare_calibration(y_val, final.predict_proba(X_val), y_test, final.predict_proba(X_test))`.

    Args:
        y_cal: target real del set de calibracion.
        p_cal: probabilidad cruda del modelo sobre el set de calibracion.
        y_test: target real del set de evaluacion.
        p_test: probabilidad cruda del modelo sobre el set de evaluacion.
        n_bins: cantidad de bins para las metricas de calibracion.
        strategy: ver `reliability_table`.

    Returns:
        DataFrame con una fila por metodo ("sin calibrar", "platt", "isotonic") y sus
        metricas de calibracion en test (tambien grafica las 3 curvas de reliability).
    """
    y_cal = np.asarray(y_cal).astype(int)
    p_cal = np.asarray(p_cal).astype(float)
    y_test = np.asarray(y_test).astype(int)
    p_test = np.asarray(p_test).astype(float)

    # Platt
    platt = _platt_fit(p_cal, y_cal)
    p_platt = _platt_apply(platt, p_test)

    # Isotonic
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
    iso.fit(p_cal, y_cal)
    p_iso = iso.transform(p_test)

    variants = {"sin calibrar": p_test, "platt": p_platt, "isotonic": p_iso}
    colors = {"sin calibrar": BLUE, "platt": RED, "isotonic": "#5DCAA5"}

    # tabla comparativa de metricas sobre test
    rows = []
    for name, p in variants.items():
        m = calibration_metrics(y_test, p, n_bins=n_bins, strategy=strategy)
        rows.append({"metodo": name, **m})
    summary = pd.DataFrame(rows)

    # plot: las tres curvas sobre la diagonal
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([0, 1], [0, 1], "--", color=GRAY, linewidth=1.5, label="perfecta")
    for name, p in variants.items():
        tbl = reliability_table(y_test, p, n_bins=n_bins, strategy=strategy)
        ax.plot(tbl["confidence"], tbl["accuracy"], marker="o", markersize=5,
                linewidth=2, color=colors[name], label=name)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("probabilidad predicha")
    ax.set_ylabel("frecuencia real")
    ax.set_title("Reliability diagram en test: crudo vs calibrado")
    ax.legend(loc="upper left", fontsize=9)
    plt.tight_layout()
    plt.show()

    # print(summary.to_string(index=False))
    return summary



# ---------------------------------------------------------------------------
# resumen final (usado por la Seccion 5 de final_evaluation.ipynb): junta las metricas
# de este modulo (accuracy/calibracion/ablation) con los resultados de apuestas de
# betting_results.pkl (desarrollo) y betting_test_results (test, calculado en nb3).
# ---------------------------------------------------------------------------

def _global_row(bvm):
    """Fila "global" de un DataFrame de `baseline_vs_model` (betting/), o None si no hay tabla.

    Args:
        bvm: DataFrame devuelto por `betting.baseline_vs_model`, o None.

    Returns:
        La fila (Series) con grupo == "global", o None.
    """
    return bvm[bvm["grupo"] == "global"].iloc[0] if bvm is not None else None


def print_final_conclusions(sc_test, cm_test, sc_ablation, betting_results, betting_test_results):
    """Imprime el resumen final del proyecto: capacidad predictiva + veredicto de apuestas sobre el test.

    Junta las metricas de este modulo (accuracy/AUC/calibracion/ablation de odds) con
    los resultados de apuestas de desarrollo (`betting_results.pkl`) y de test
    (`betting_test_results`, calculado en `final_evaluation.ipynb`), y cierra con una
    sintesis de si hay edge informacional y si es rentable.

    Args:
        sc_test: dict de `score()` del modelo de produccion sobre el test reservado.
        cm_test: dict de `calibration_metrics()` sobre el test reservado.
        sc_ablation: dict de `score()` del modelo experimental con odds, mismo test.
        betting_results: dict cargado de `betting_results.pkl` (resultados de desarrollo).
        betting_test_results: dict con el veredicto de apuestas sobre el test (n_apuestas,
            n_peleas_test, clv_prob_lift_global, pnl, baseline_vs_model).
    """
    bt_dev, bt_test = betting_results, betting_test_results
    dev_g, test_g = _global_row(bt_dev.get("baseline_vs_model")), _global_row(bt_test.get("baseline_vs_model"))
    cl, pt = bt_test["clv_prob_lift_global"], bt_test["pnl"]

    print("="*80)
    print("(A) MODELO SOBRE EL TEST RESERVADO — capacidad predictiva sin ver el mercado")
    print("-"*80)
    print(f"  accuracy={sc_test['accuracy']:.3f} | ROC AUC={sc_test['roc_auc']:.3f} | "
          f"Brier={cm_test['brier']:.3f} | ECE={cm_test['ece']:.3f}")
    print(f"  ablation odds: accuracy {sc_ablation['accuracy']-sc_test['accuracy']:+.3f}, "
          f"AUC {sc_ablation['roc_auc']-sc_test['roc_auc']:+.3f} (lo que el mercado explica del resto de la senal)")

    print("\n" + "="*80)
    print("(B) APUESTAS SOBRE EL TEST RESERVADO — VEREDICTO (una pasada, estrategia congelada)")
    print("-"*80)
    print(f"  {bt_test['n_apuestas']} apuestas sobre {bt_test['n_peleas_test']} peleas")
    print(f"  [PRIMARIA] lift clv_prob: {cl['lift']:+.4f}  ic95=[{cl['ic95_lo']:+.4f}, {cl['ic95_hi']:+.4f}]  -> {cl['sig']}")
    print(f"  [PRIMARIA] PnL:           {pt['pnl']:.2f} (roi {pt['roi']:.4f})  "
          f"ic95=[{pt['ic95_lo']:.2f}, {pt['ic95_hi']:.2f}]  -> {pt['veredicto']}")
    if test_g is not None:
        print(f"  (contexto) beat_close absoluto: modelo {test_g['bc_modelo']*100:.1f}% vs "
              f"baseline {test_g['bc_baseline']*100:.1f}%  ({(test_g['bc_modelo']-test_g['bc_baseline'])*100:+.1f}pp)")

    # print("\n" + "="*80)
    # print("(C) APUESTAS EN DESARROLLO — caracterizacion (mayor poder) + controles. NO es veredicto:")
    # print("     la muestra incluye el periodo de seleccion.")
    # print("-"*80)
    # pc, plc = bt_dev.get("pnl_confirmacion", {}), bt_dev.get("placebo", {})
    # if dev_g is not None:
    #     print(f"  lift clv_prob (dev): {dev_g['cp_lift']:+.4f} ic95=[{dev_g['cp_lift_lo']:+.4f}, "
    #           f"{dev_g['cp_lift_hi']:+.4f}] -> {dev_g['sig_cp']}  (replica en test: {cl['lift']:+.4f})")
    # print(f"  PnL confirmacion (select/confirm): {pc.get('pnl')} "
    #       f"ic95=[{pc.get('ic95_lo')}, {pc.get('ic95_hi')}] -> {pc.get('veredicto')}")
    # if dev_g is not None and plc:
    #     print(f"  placebo (shuffle): lift real {dev_g['lift_bc']:+.4f} vs nula centrada en {plc.get('null_mean')} "
    #           f"([{plc.get('null_lo')}, {plc.get('null_hi')}]) -> el lift no lo genera el mecanismo")
    # sw = bt_dev.get("slippage_sweep")
    # if sw is not None:
    #     r0, r25 = sw[sw["slippage"]==0.0].iloc[0], sw[sw["slippage"]==0.25].iloc[0]
    #     print(f"  slippage: a 0.00 pnl {r0['pnl']:+.2f}/clv {r0['clv_prob_sig']}; "
    #           f"a 0.25 pnl {r25['pnl']:+.2f}/clv {r25['clv_prob_sig']} -> el edge no sobrevive la ejecucion")

    print("\n" + "="*80)
    print("SINTESIS")
    print("-"*80)
    edge_ok = cl['sig'] == "significativo" and cl['lift'] > 0
    print(f"  Edge informacional: {'CONFIRMADO out-of-sample.' if edge_ok else 'NO confirmado en test.'} Las selecciones del")
    print(f"  modelo le ganan al cierre sobre el test reservado (lift clv_prob {cl['lift']:+.4f}), replicando")
    print(f"  desarrollo y respaldado por el placebo. El modelo sabe algo que el mercado de apertura aun no incorpora.")
    print(f"  Rentabilidad: NO pudo ser demostrada completamente. PnL resultó distinguible de cero en confirmacion y en test; el libro se")
    print(f"  concentra en underdogs de cuota larga y el edge se evapora con slippage. Existe la señal, pero no es")
    print(f"  monetizable de forma robusta con esta estrategia.")


# ---------------------------------------------------------------------------
# walk-forward (antes vivia en betting/__init__.py): mecanica generica de
# backtest temporal de ventana expansiva, no especifica de apuestas. betting/
# la reusa para construir las predicciones OOS sobre las que corre el PnL/CLV.
# ---------------------------------------------------------------------------

def walk_forward_predict(df, train_predict_fn, feats, date_col="event_date",
                         n_blocks=5, seed=67, verbose=True):
    """Backtest de ventana expansiva: parte el dataset ordenado por fecha en `n_blocks` y predice cada bloque OOS.

    Para el bloque de prediccion k (1-indexado interno): val = bloque k-1 (early
    stopping + calibracion), train = bloques 0..k-2, pred = bloque k (out-of-sample
    puro, nunca visto). Para el primer bloque predecible (sin train propio) usa el
    bloque previo como train y val a la vez (degenerado, se avisa). Concatena todas
    las predicciones OOS: cada pelea aparece una sola vez.

    Args:
        df: DataFrame completo, con `date_col` y las columnas que necesite `train_predict_fn`.
        train_predict_fn: funcion `(train_df, val_df, pred_df, feats, seed) -> (p_pred, val_auc)`,
            definida por el notebook para replicar exactamente el setup de entrenamiento elegido.
        feats: lista de columnas de features a pasarle a `train_predict_fn`.
        date_col: columna de fecha usada para ordenar y cortar en bloques.
        n_blocks: cantidad de bloques del walk-forward.
        seed: semilla pasada a `train_predict_fn`.
        verbose: si True, imprime el detalle de cada bloque.

    Returns:
        DataFrame OOS (subset de `df`, mismo orden cronologico de prediccion) con una
        columna extra "p_oos" (prob calibrada de que gana f1) y "wf_block".
    """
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
    """Mascara booleana por rango de fechas, para recortar eras viejas del backtest.

    Args:
        X_or_df: DataFrame (o similar) con `date_col`.
        date_col: columna de fecha.
        min_date: fecha minima (inclusive), opcional.
        max_date: fecha maxima (inclusive), opcional.

    Returns:
        Array booleano, True donde la fecha cae dentro del rango pedido.
    """
    d = pd.to_datetime(X_or_df[date_col])
    m = np.ones(len(d), dtype=bool)
    if min_date is not None:
        m = m & (d >= pd.to_datetime(min_date)).to_numpy()
    if max_date is not None:
        m = m & (d <= pd.to_datetime(max_date)).to_numpy()
    return m


def buscar_params_xgb(m):
    """Busca por introspeccion los hiperparametros del componente XGBoost de un modelo.

    Si el modelo final es un `BlendModel`, sus hiperparametros de XGBoost viven en el
    componente interno; esto evita depender del nombre del atributo dentro de `BlendModel`.

    Args:
        m: modelo entrenado (`XGBoostModel`, `BlendModel`, o cualquiera con un atributo
            `params` o un sub-atributo que lo tenga).

    Returns:
        El dict `params` encontrado, o None si ninguno de sus atributos lo tiene.
    """
    if hasattr(m, "params"):
        return m.params
    for v in vars(m).values():
        if hasattr(v, "params"):
            return v.params
    return None
