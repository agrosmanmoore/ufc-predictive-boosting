import os
import re
import json
import hashlib
from datetime import datetime

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, roc_auc_score


def _slug(text):
    # convierte una etiqueta libre en algo apto para nombre de archivo
    text = re.sub(r"[^\w\-]+", "_", str(text).strip().lower())
    return text.strip("_")[:40]


def _fingerprint(X, y=None):
    # huella digital del dataset: cambia si y solo si cambia el contenido,
    # las columnas o el tamanio. NO guarda los datos, solo un hash corto.
    h = hashlib.sha256()
    cols = sorted(map(str, X.columns))
    h.update("|".join(cols).encode())                                  # columnas (sin importar el orden)
    h.update(pd.util.hash_pandas_object(X, index=False).values.tobytes())  # contenido de las features
    if y is not None:
        ys = pd.Series(np.asarray(y))
        h.update(pd.util.hash_pandas_object(ys, index=False).values.tobytes())  # contenido del target
    return h.hexdigest()[:12], f"{X.shape[0]}x{X.shape[1]}"


def _auto_metrics(model, X, y):
    # calcula el set de metricas estandar. asume la convencion del proyecto:
    # model.predict_proba(X) devuelve P(f1 gana) en 1-D.
    p = np.asarray(model.predict_proba(X)).ravel()
    out = {
        "accuracy": accuracy_score(y, (p >= 0.5).astype(int)),
        "roc_auc": roc_auc_score(y, p),
    }
    try:
        # reutiliza el modulo de calibracion si esta disponible
        from calibration import calibration_metrics
        cm = calibration_metrics(y, p)
        out.update({"brier": cm["brier"], "log_loss": cm["log_loss"], "ece": cm["ece"]})
    except Exception:
        pass
    return out


def log_run(model, params, X_train, y_train, X_val, y_val, X_test, y_test,
            label="", split_config=None, metrics=None, eval_on="val",
            registry_path="model_registry.csv", artifacts_dir="model_runs",
            save_model=True):
    # registra una corrida: guarda el modelo, las huellas de los 3 splits,
    # los hiperparametros y las metricas, y agrega una fila al CSV indice.
    #
    # eval_on: "val" (default, metrica de desarrollo) o "test" (solo para el modelo final).
    #          se evita medir en test repetidamente para no contaminar la decision.
    os.makedirs(artifacts_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = timestamp if not label else f"{timestamp}_{_slug(label)}"
    run_dir = os.path.join(artifacts_dir, run_id)
    os.makedirs(run_dir, exist_ok=True)

    # --- metricas ---
    if metrics is None:
        X_eval, y_eval = (X_test, y_test) if eval_on == "test" else (X_val, y_val)
        metrics = _auto_metrics(model, X_eval, y_eval)

    # --- huellas de los datasets ---
    tr_hash, tr_shape = _fingerprint(X_train, y_train)
    va_hash, va_shape = _fingerprint(X_val, y_val)
    te_hash, te_shape = _fingerprint(X_test, y_test)

    # --- guardar el modelo (binario, aparte del indice) ---
    model_path = ""
    if save_model:
        model_path = os.path.join(run_dir, "model.joblib")
        joblib.dump(model, model_path)

    # --- fila del indice ---
    row = {
        "run_id": run_id,
        "timestamp": timestamp,
        "label": label,
        "model_type": type(model).__name__,
        "eval_set": eval_on,
        "n_features": int(X_train.shape[1]),
        **{k: round(float(v), 5) for k, v in metrics.items()},
        "params": json.dumps(params, default=str, sort_keys=True),
        "split_config": json.dumps(split_config or {}, default=str, sort_keys=True),
        "train_hash": tr_hash, "train_shape": tr_shape,
        "val_hash": va_hash, "val_shape": va_shape,
        "test_hash": te_hash, "test_shape": te_shape,
        "model_path": model_path,
    }

    # --- registro completo de la corrida, en JSON, por si queres el detalle ---
    with open(os.path.join(run_dir, "run.json"), "w") as f:
        json.dump(row, f, indent=2)

    # --- escribir el CSV indice (reescribe todo para alinear columnas si cambian) ---
    if os.path.exists(registry_path):
        reg = pd.read_csv(registry_path)
        reg = pd.concat([reg, pd.DataFrame([row])], ignore_index=True)
    else:
        reg = pd.DataFrame([row])
    reg.to_csv(registry_path, index=False)

    print(f"Corrida registrada: {run_id}")
    metric_str = "  ".join(f"{k}={v:.4f}" for k, v in metrics.items())
    print(f"  metricas ({eval_on}): {metric_str}")
    print(f"  datasets: train {tr_shape} [{tr_hash}] | val {va_shape} [{va_hash}] | test {te_shape} [{te_hash}]")
    return run_id


def load_registry(registry_path="model_registry.csv"):
    # devuelve el indice como DataFrame para comparar corridas
    return pd.read_csv(registry_path)


def load_run(run_id, artifacts_dir="model_runs"):
    # recupera el modelo guardado y el registro completo de una corrida
    run_dir = os.path.join(artifacts_dir, run_id)
    with open(os.path.join(run_dir, "run.json")) as f:
        record = json.load(f)
    model_path = record.get("model_path", "")
    model = joblib.load(model_path) if model_path and os.path.exists(model_path) else None
    return model, record
