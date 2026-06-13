import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

# mismo estilo que analysis.py
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

BLUE = "#7ba8e0"
RED = "#e07b7b"
GRAY = "#888780"


def reliability_table(y_true, y_proba, n_bins=10, strategy="uniform"):
    # arma la tabla del reliability diagram: por cada bin, la confianza media
    # (proba predicha promedio) contra la accuracy real (fraccion que gano de verdad).
    # strategy="uniform" -> bins de ancho fijo; "quantile" -> bins con igual cantidad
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
    # devuelve las metricas escalares de calibracion en un solo dict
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
    # diagnostico principal: reliability diagram + histograma de probas + metricas.
    # uso tipico: eda_calibration(y_val, final.predict_proba(X_val))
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
    # Platt: regresion logistica sobre el logit de la proba cruda
    z = np.log(np.clip(p_cal, 1e-6, 1 - 1e-6) / (1 - np.clip(p_cal, 1e-6, 1 - 1e-6)))
    lr = LogisticRegression()
    lr.fit(z.reshape(-1, 1), np.asarray(y_cal).astype(int))
    return lr


def _platt_apply(lr, p):
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    return lr.predict_proba(z.reshape(-1, 1))[:, 1]


def compare_calibration(y_cal, p_cal, y_test, p_test, n_bins=10, strategy="uniform"):
    # ajusta Platt e isotonic sobre el set de calibracion (val) y los evalua en test.
    # respeta el split: se aprende el calibrador en datos distintos a los del reporte final.
    # uso: compare_calibration(y_val, final.predict_proba(X_val), y_test, final.predict_proba(X_test))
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

    print(summary.to_string(index=False))
    return summary
