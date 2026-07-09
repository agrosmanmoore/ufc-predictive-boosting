import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score


def _encode_like(X, col, ref_cols):
    """One-hot encodea una columna categorica reindexada contra columnas de referencia ya fijas.

    Args:
        X: DataFrame que contiene `col`.
        col: nombre de la columna categorica a encodear.
        ref_cols: columnas dummy de referencia (tipicamente las de train), para que
            eval/test queden con exactamente las mismas columnas aunque les falten o
            sobren categorias.

    Returns:
        DataFrame con `col` reemplazada por sus dummies reindexadas.
    """
    dummies = pd.get_dummies(X[col], prefix=col, drop_first=True)
    dummies = dummies.reindex(columns=ref_cols, fill_value=0)
    return pd.concat([X.drop(columns=col), dummies], axis=1)


def balance_dataset(df, target="fighter_1_won"):
    """Duplica el dataset intercambiando las esquinas f1/f2 de cada pelea (data augmentation).

    Por cada fila original agrega una fila espejo con f1 y f2 invertidos (columnas
    `f1_*`/`f2_*` renombradas, `fighter_1_id`/`fighter_2_id` swapeados, target invertido
    y las columnas `diff_*` negadas), asi el modelo deja de aprender un sesgo de
    "quien es f1" y ve cada pelea desde ambos lados.

    Args:
        df: DataFrame con las columnas f1_*/f2_*/diff_* y el target.
        target: columna target a invertir en las filas espejo.

    Returns:
        DataFrame con el doble de filas (original + espejo), mismas columnas que `df`.
    """
    rename = {}
    for col in df.columns:
        if col.startswith("f1_"):
            rename[col] = "f2_" + col[3:]
        elif col.startswith("f2_"):
            rename[col] = "f1_" + col[3:]
    rename["fighter_1_id"] = "fighter_2_id"
    rename["fighter_2_id"] = "fighter_1_id"

    swapped = df.rename(columns=rename)
    swapped[target] = 1 - df[target]

    diff_cols = [c for c in df.columns if c.startswith("diff_")]
    for c in diff_cols:
        swapped[c] = -pd.to_numeric(df[c], errors="coerce")

    swapped = swapped[df.columns]
    return pd.concat([df, swapped], ignore_index=True)


def temporal_split(df, eval_size=0.1, test_size=0.1, date_col="event_date", target="fighter_1_won", drop_cols=None, augment_train=False, verbose=True):
    """Split temporal canonico del proyecto: train / eval / test ordenados por fecha, sin mezclar.

    Ordena por `date_col` y corta en tres tramos consecutivos (train mas viejo, test mas
    nuevo), para que nunca haya leakage del futuro hacia el pasado. Opcionalmente
    aumenta train con `balance_dataset`. Delega en `to_features` la seleccion final de
    columnas y la codificacion de categoricas.

    Args:
        df: DataFrame completo, con `date_col` y `target`.
        eval_size: fraccion del dataset para el tramo de validacion.
        test_size: fraccion del dataset para el tramo de test (el mas nuevo).
        date_col: columna de fecha usada para ordenar y cortar.
        target: columna target.
        drop_cols: columnas extra a excluir del feature set, ademas de `DEFAULT_DROP`.
        augment_train: si True, aplica `balance_dataset` solo sobre train.
        verbose: si True, imprime los cortes de fecha y el tamano de cada tramo.

    Returns:
        (X_train, X_eval, X_test, y_train, y_eval, y_test), tal como los arma `to_features`.
    """
    df = df.sort_values(date_col).reset_index(drop=True)
    n = len(df)

    eval_idx = int(n * (1 - test_size - eval_size))
    test_idx = int(n * (1 - test_size))
    eval_date = df.iloc[eval_idx][date_col]
    test_date = df.iloc[test_idx][date_col]

    train = df[df[date_col] < eval_date].reset_index(drop=True)
    eval_ = df[(df[date_col] >= eval_date) & (df[date_col] < test_date)].reset_index(drop=True)
    test = df[df[date_col] >= test_date].reset_index(drop=True)

    if augment_train:
        train = balance_dataset(train, target).sample(frac=1, random_state=0).reset_index(drop=True)

    if verbose:
        if augment_train:
            print(f"Train augmentado: {len(train):,} peleas")
        print(f"Eval cutoff: {pd.to_datetime(eval_date).date()}")
        print(f"Test cutoff: {pd.to_datetime(test_date).date()}")
        print(f"Train:{len(train):,} peleas")
        print(f"Eval: {len(eval_):,} peleas({len(eval_)/n*100:.1f}%)")
        print(f"Test: {len(test):,} peleas({len(test)/n*100:.1f}%)")

    return to_features(train, eval_, test, date_col=date_col, target=target, drop_cols=drop_cols)

DEFAULT_DROP = [
    "event_date", "fighter_1_won", "fight_id", "event_id", "event_name",
    "fighter_1_id", "fighter_2_id", "f1_name", "f2_name",
    "f1_dob", "f2_dob", "f1_stance", "f2_stance", "weight_class",
    "winner", "result", "result_details", "finish_round",
    "finish_time", "total_fight_seconds",
    "ko_win", "sub_win", "decision_win", "draw", "no_contest",
    "referee", "event_city", "event_country",
]

def to_features(train, eval_, test, date_col="event_date", target="fighter_1_won", drop_cols=None):
    """Separa train/eval/test ya cortados en X/y, con metadata e identificadores afuera del feature set.

    Dropea `DEFAULT_DROP` (metadata, identificadores, y cualquier columna que sea
    resultado de la pelea) mas `drop_cols`, one-hot encodea las categoricas restantes
    (ref = las categorias vistas en train) y castea todo a numerico.

    Args:
        train: DataFrame de entrenamiento.
        eval_: DataFrame de validacion.
        test: DataFrame de test.
        date_col: no se usa para filtrar aca (ya viene cortado), solo por simetria de firma.
        target: columna target a extraer como y.
        drop_cols: columnas extra a excluir del feature set, ademas de `DEFAULT_DROP`.

    Returns:
        (X_train, X_eval, X_test, y_train, y_eval, y_test).
    """

    default_drop = DEFAULT_DROP
    drop_cols = list(set(default_drop + (drop_cols or [])))
    drop_cols = [c for c in drop_cols if c in train.columns]
    feature_cols = [c for c in train.columns if c not in drop_cols]

    X_train = train[feature_cols].copy()
    X_eval = eval_[feature_cols].copy()
    X_test = test[feature_cols].copy()
    y_train = train[target]
    y_eval = eval_[target]
    y_test = test[target]

    cat_cols = [c for c in feature_cols if X_train[c].dtype == "object"]
    if cat_cols:
        for col in cat_cols:
            ref = pd.get_dummies(X_train[col], prefix=col, drop_first=True).columns
            X_train = _encode_like(X_train, col, ref)
            X_eval = _encode_like(X_eval, col, ref)
            X_test = _encode_like(X_test, col, ref)

    X_train = X_train.apply(pd.to_numeric, errors="coerce")
    X_eval = X_eval.apply(pd.to_numeric, errors="coerce")
    X_test = X_test.apply(pd.to_numeric, errors="coerce")

    return X_train, X_eval, X_test, y_train, y_eval, y_test


def compare_boosting(X_train, X_eval, y_train, y_eval, seed=0):
    """Entrena xgboost/lightgbm/catboost/histgbm con early stopping y compara accuracy/AUC en eval.

    Args:
        X_train: features de entrenamiento.
        X_eval: features de validacion (early stopping + metricas).
        y_train: target de entrenamiento.
        y_eval: target de validacion.
        seed: semilla de los 4 modelos.

    Returns:
        DataFrame con una fila por modelo (model, accuracy, roc_auc), ordenado por AUC descendente.
    """
    models = {
        "xgboost": XGBClassifier(eval_metric="logloss", n_estimators=1000, early_stopping_rounds=50, random_state=seed),
        "lightgbm": LGBMClassifier(n_estimators=1000, verbose=-1, random_state=seed),
        "catboost": CatBoostClassifier(iterations=2000, early_stopping_rounds=50, verbose=0, random_seed=seed),
        "hist_gbm": HistGradientBoostingClassifier(max_iter=2000, early_stopping=True, validation_fraction=0.1, random_state=seed),
    }
    results = []
    for name, model in models.items():
        if name == "xgboost":
            model.fit(X_train, y_train, eval_set=[(X_eval, y_eval)], verbose=False)
        elif name == "lightgbm":
            import lightgbm as lgb
            model.fit(X_train, y_train, eval_set=[(X_eval, y_eval)], callbacks=[lgb.early_stopping(50, verbose=False)])
        elif name == "catboost":
            model.fit(X_train, y_train, eval_set=(X_eval, y_eval))
        else:
            model.fit(X_train, y_train)
        proba = model.predict_proba(X_eval)[:, 1]
        pred = (proba >= 0.5).astype(int)
        results.append({
            "model": name,
            "accuracy": accuracy_score(y_eval, pred),
            "roc_auc": roc_auc_score(y_eval, proba),
        })
    return pd.DataFrame(results).sort_values("roc_auc", ascending=False)


def plot_scores(results, label_col, title=""):
    """Grafico de barras horizontales de accuracy por configuracion (y por modelo, si aplica).

    Args:
        results: DataFrame con al menos `label_col` y una columna "accuracy"; si tiene
            columna "model", separa cada barra por config + modelo.
        label_col: columna a usar como etiqueta de cada configuracion.
        title: titulo del grafico.
    """
    # barras de accuracy por configuracion, separando por modelo si esa columna existe
    data = results.copy()
    if "model" in data.columns:
        data["name"] = data[label_col].astype(str) + " | " + data["model"].astype(str)
    else:
        data["name"] = data[label_col].astype(str)
    data = data.sort_values("accuracy")
    fig, ax = plt.subplots(figsize=(8, max(3, 0.4 * len(data))))
    ax.barh(data["name"], data["accuracy"])
    ax.set_xlim(0.5, max(0.75, float(data["accuracy"].max()) + 0.03))
    ax.set_xlabel("accuracy")
    ax.set_title(title)
    for i, v in enumerate(data["accuracy"]):
        ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=8)
    plt.tight_layout()
    plt.show()

def _prepare_fold(train, valid, target="fighter_1_won", drop_cols=None, augment_train=False):
    """Arma X/y de un fold de CV/walk-forward con el mismo drop y encoding que `to_features`.

    Args:
        train: DataFrame de entrenamiento del fold.
        valid: DataFrame de validacion del fold.
        target: columna target.
        drop_cols: columnas extra a excluir del feature set, ademas de `DEFAULT_DROP`.
        augment_train: si True, aplica `balance_dataset` solo sobre train.

    Returns:
        (X_train, X_valid, y_train, y_valid).
    """
    if augment_train:
        train = balance_dataset(train, target).sample(frac=1, random_state=0).reset_index(drop=True)

    # mismo drop por defecto que to_features(), para que el feature set de un fold
    # de walk-forward/CV sea consistente con el del split temporal principal
    default_drop = list(DEFAULT_DROP) + ([target] if target not in DEFAULT_DROP else [])
    drop_cols = list(set(default_drop + (drop_cols or [])))
    drop_cols = [c for c in drop_cols if c in train.columns]
    feature_cols = [c for c in train.columns if c not in drop_cols]

    X_train = train[feature_cols].copy()
    X_valid = valid[feature_cols].copy()
    y_train = train[target]
    y_valid = valid[target]

    cat_cols = [c for c in feature_cols if X_train[c].dtype == "object"]
    for col in cat_cols:
        ref = pd.get_dummies(X_train[col], prefix=col, drop_first=True).columns
        X_train = _encode_like(X_train, col, ref)
        X_valid = _encode_like(X_valid, col, ref)

    X_train = X_train.apply(pd.to_numeric, errors="coerce")
    X_valid = X_valid.apply(pd.to_numeric, errors="coerce")
    return X_train, X_valid, y_train, y_valid

def temporal_cv_folds(df, n_folds=4, test_size=0.1, date_col="event_date"):
    """Folds de CV temporal (expanding window) sobre el periodo de desarrollo, dejando el test final afuera.

    Args:
        df: DataFrame completo, con `date_col`.
        n_folds: cantidad de folds a generar.
        test_size: fraccion final del dataset excluida por completo (el test reservado).
        date_col: columna de fecha usada para ordenar y cortar.

    Returns:
        Lista de `n_folds` tuplas `(train, valid)` (DataFrames), en orden cronologico:
        cada fold de validacion es un tramo del 10% de la dev, y su train es todo lo
        anterior a ese tramo (ventana expansiva).
    """
    # expanding window sobre la porcion de desarrollo, el test final queda afuera
    df = df.sort_values(date_col).reset_index(drop=True)
    n = len(df)
    dev = df.iloc[:int(n * (1 - test_size))]
    n_dev = len(dev)

    # los bloques de validacion son los ultimos n_folds tramos de la dev, de 10% cada uno
    fold_size = int(n_dev * 0.1)
    folds = []
    for i in range(n_folds):
        valid_end = n_dev - i * fold_size
        valid_start = valid_end - fold_size
        train = dev.iloc[:valid_start]
        valid = dev.iloc[valid_start:valid_end]
        folds.append((train, valid))
    return folds[::-1]

from concurrent.futures import ThreadPoolExecutor

def tune_xgboost_cv(df, n_iter=40, n_folds=4, augment_train=True, seed=0, n_threads=8):
    """Random search de hiperparametros de XGBoost con CV temporal expansiva, en paralelo por config.

    Muestrea `n_iter` combinaciones del espacio de hiperparametros y evalua cada una
    sobre los `n_folds` de `temporal_cv_folds` (mismos folds para todas las configs).

    Args:
        df: DataFrame de desarrollo completo (antes del split), con `date_col`/target.
        n_iter: cantidad de combinaciones de hiperparametros a probar.
        n_folds: cantidad de folds de CV temporal.
        augment_train: si True, aumenta el train de cada fold con `balance_dataset`.
        seed: semilla del sampleo de hiperparametros y de los modelos.
        n_threads: cantidad de configs evaluadas en paralelo (threads).

    Returns:
        DataFrame con una fila por combinacion probada (hiperparametros + auc_mean/std,
        acc_mean/std, mean_best_iteration), ordenado por acc_mean descendente.
    """
    rng = np.random.default_rng(seed)
    space = {
        "max_depth": [2, 3, 4, 5, 6, 8, 10, 12, 14],
        "learning_rate": [0.005, 0.01, 0.02, 0.05, 0.1, 0.2],
        "min_child_weight": [1, 3, 5, 10, 20],
        "subsample": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.4, 0.5, 0.6, 0.7, 0.8, 1.0],
        "gamma": [0, 0.1, 0.5, 1.0, 2.0],
        "reg_alpha": [0, 0.1, 0.5, 1.0, 5.0, 10.0, 20.0],
        "reg_lambda": [0.5, 1.0, 5.0, 10.0, 20.0, 30.0, 50.0],
    }
    folds = temporal_cv_folds(df, n_folds=n_folds)
    prepared = [_prepare_fold(tr, va, augment_train=augment_train) for tr, va in folds]

    sampled = [{key: vals[rng.integers(len(vals))] for key, vals in space.items()} for _ in range(n_iter)]

    def evaluate(params):
        aucs = []
        accs = []
        iters = []
        for X_tr, X_va, y_tr, y_va in prepared:
            model = XGBClassifier(
                n_estimators=2000,
                early_stopping_rounds=100,
                eval_metric="error",
                random_state=seed,
                n_jobs=1,
                **params,
            )
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            proba = model.predict_proba(X_va)[:, 1]
            aucs.append(roc_auc_score(y_va, proba))
            accs.append(accuracy_score(y_va, (proba >= 0.5).astype(int)))
            iters.append(model.best_iteration)
        return {**params,
                "auc_mean": np.mean(aucs),
                "auc_std": np.std(aucs),
                "acc_mean": np.mean(accs),
                "acc_std": np.std(accs),
                "mean_best_iteration": int(np.mean(iters))}

    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        results = list(ex.map(evaluate, sampled))

    return pd.DataFrame(results).sort_values("acc_mean", ascending=False).reset_index(drop=True)
