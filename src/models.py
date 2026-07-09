import joblib
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression

XGB_TUNED = {'max_depth': 4, 'learning_rate': 0.05, 'min_child_weight': 20, 'subsample': 0.5, 'colsample_bytree': 0.7, 'gamma': 1.0, 'reg_alpha': 5.0, 'reg_lambda': 30.0}


class XGBoostModel:
    """Wrapper de XGBClassifier con early stopping sobre val y utilidades del proyecto.

    Entrena con `train` y monitorea con `val` (para el early stopping); `test`, si se
    pasa, se guarda intacto en `fit()` y solo se toca con `evaluate_test()`.
    """

    def __init__(self, params=None, n_estimators=2000, early_stopping_rounds=100, seed=0):
        """Configura el modelo (no entrena nada todavia, eso lo hace `fit()`).

        Args:
            params: dict de hiperparametros de XGBoost. Si es None, usa `XGB_TUNED`.
            n_estimators: cantidad maxima de arboles/rondas de boosting.
            early_stopping_rounds: rondas sin mejora en val antes de frenar.
            seed: semilla de XGBoost.
        """
        self.params = params or dict(XGB_TUNED)
        self.n_estimators = n_estimators
        self.early_stopping_rounds = early_stopping_rounds
        self.seed = seed
        self.model = None
        self.history = None

    def fit(self, X_train, y_train, X_val, y_val, X_test=None, y_test=None):
        """Entrena el modelo con early stopping sobre val.

        Args:
            X_train: features de entrenamiento.
            y_train: target de entrenamiento.
            X_val: features de validacion, usadas para el early stopping.
            y_val: target de validacion.
            X_test: features de test, opcional; se guarda sin usar (solo la toca
                `evaluate_test()`, una unica vez al cerrar el proyecto).
            y_test: target de test, opcional, ver `X_test`.

        Returns:
            self, para poder encadenar `XGBoostModel(...).fit(...)`.
        """
        self.X_test = X_test
        self.y_test = y_test
        self.model = XGBClassifier(
            n_estimators=self.n_estimators,
            early_stopping_rounds=self.early_stopping_rounds,
            eval_metric=["logloss", "error", "auc"],
            random_state=self.seed,
            **self.params,
        )
        # validation_0 es train y validation_1 es val en evals_result
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_train, y_train), (X_val, y_val)],
            verbose=False,
        )
        self.history = self.model.evals_result()
        return self

    def score(self, X, y):
        """Accuracy y ROC AUC del modelo sobre un set dado.

        Args:
            X: features.
            y: target real.

        Returns:
            Dict con "accuracy" y "roc_auc".
        """
        proba = self.model.predict_proba(X)[:, 1]
        pred = (proba >= 0.5).astype(int)
        return {"accuracy": accuracy_score(y, pred), "roc_auc": roc_auc_score(y, proba)}

    def predict_proba(self, X):
        """Probabilidad de que gane f1, en 1-D.

        Args:
            X: features.

        Returns:
            Array 1-D con P(gana f1).
        """
        return self.model.predict_proba(X)[:, 1]

    def score_selective(self, X, y, confidence=0.6):
        """Accuracy restringida a las peleas donde el modelo esta "seguro" de un lado.

        Solo predice las peleas donde la probabilidad supera el umbral de confianza
        para cualquiera de los dos lados; el resto se saltea y no cuenta en la accuracy.

        Args:
            X: features.
            y: target real.
            confidence: umbral de confianza en (0.5, 1]; se predice si p >= confidence
                o p <= 1 - confidence.

        Returns:
            Dict con confidence, coverage (fraccion de peleas que se animo a predecir),
            n_pred y accuracy sobre esas peleas.
        """
        proba = self.predict_proba(X)
        y = np.asarray(y)
        mask = (proba >= confidence) | (proba <= 1 - confidence)
        n = int(mask.sum())
        if n == 0:
            return {"confidence": confidence, "coverage": 0.0, "n_pred": 0, "accuracy": float("nan")}
        pred = (proba[mask] >= 0.5).astype(int)
        return {
            "confidence": confidence,
            "coverage": n / len(y),
            "n_pred": n,
            "accuracy": accuracy_score(y[mask], pred),
        }

    def selective_sweep(self, X, y, confidences=(0.55, 0.6, 0.65, 0.7, 0.75)):
        """Tabla de accuracy vs coverage para distintos umbrales de confianza.

        Args:
            X: features.
            y: target real.
            confidences: umbrales de confianza a barrer (ver `score_selective`).

        Returns:
            DataFrame con una fila por umbral (confidence, coverage, n_pred, accuracy).
        """
        import pandas as pd
        return pd.DataFrame([self.score_selective(X, y, c) for c in confidences])

    def plot_selective_sweep(self, X, y, confidences=np.linspace(0.5, 0.9, 50)):
        """Grafica accuracy y coverage en funcion del umbral de confianza.

        Args:
            X: features.
            y: target real.
            confidences: umbrales de confianza a barrer (ver `score_selective`).
        """
        sweep = self.selective_sweep(X, y, confidences)
        fig, ax1 = plt.subplots(figsize=(8, 5))
        ax1.plot(sweep["confidence"], sweep["accuracy"], marker="o", label="accuracy")
        ax1.set_xlabel("confidence")
        ax1.set_ylabel("accuracy")
        ax1.set_ylim(0.5, 1.0)
        ax2 = ax1.twinx()
        ax2.plot(sweep["confidence"], sweep["coverage"], marker="o", color="orange", label="coverage")
        ax2.set_ylabel("coverage")
        ax2.set_ylim(0.0, 1.0)
        plt.title("Selective Prediction Sweep")
        fig.legend(loc="upper right", bbox_to_anchor=(0.85, 0.85))
        plt.show()

    def evaluate_test(self):
        """Evalua el modelo sobre el X_test/y_test guardados en `fit()`.

        Pensada para correrse una unica vez, al cerrar el proyecto (evalua el bloque
        de test reservado).

        Returns:
            Dict con "baseline" (accuracy de la clase mayoritaria) y las claves de `score()`.

        Raises:
            RuntimeError: si no se paso test en `fit()`.
        """
        if self.X_test is None:
            raise RuntimeError("No se paso test en fit()")
        baseline = max(self.y_test.mean(), 1 - self.y_test.mean())
        s = self.score(self.X_test, self.y_test)
        print(f"Baseline (clase mayoritaria): {baseline:.4f}")
        print(f"Accuracy: {s['accuracy']:.4f}")
        print(f"ROC-AUC:  {s['roc_auc']:.4f}")
        return {"baseline": baseline, **s}

    def feature_importance(self, top=15):
        """Feature importance nativa de XGBoost (gain), ordenada de mayor a menor.

        Args:
            top: cantidad de features a devolver.

        Returns:
            Series de pandas indexada por nombre de feature.

        Raises:
            RuntimeError: si todavia no se corrio `fit()`.
        """
        if self.model is None:
            raise RuntimeError("Correr fit() primero")
        import pandas as pd
        imp = pd.Series(self.model.feature_importances_, index=self.model.feature_names_in_)
        return imp.sort_values(ascending=False).head(top)

    def plot_metrics(self):
        """Grafica AUC y accuracy por iteracion (train vs val) del entrenamiento.

        La linea punteada marca el `best_iteration` que eligio el early stopping.

        Raises:
            RuntimeError: si todavia no se corrio `fit()`.
        """
        if self.history is None:
            raise RuntimeError("Correr fit() primero")
        train = self.history["validation_0"]
        val = self.history["validation_1"]
        rounds = range(len(train["auc"]))
        best = self.model.best_iteration

        fig, (ax_auc, ax_acc) = plt.subplots(1, 2, figsize=(12, 4))

        ax_auc.plot(rounds, train["auc"], label="train")
        ax_auc.plot(rounds, val["auc"], label="val")
        ax_auc.axvline(best, color="gray", linestyle="--", linewidth=1)
        ax_auc.set_title("ROC AUC")
        ax_auc.set_xlabel("iteraciones")
        ax_auc.set_ylabel("auc")
        ax_auc.legend()

        train_acc = [1 - e for e in train["error"]]
        val_acc = [1 - e for e in val["error"]]
        ax_acc.plot(rounds, train_acc, label="train")
        ax_acc.plot(rounds, val_acc, label="val")
        ax_acc.axvline(best, color="gray", linestyle="--", linewidth=1)
        ax_acc.set_title("Accuracy")
        ax_acc.set_xlabel("iteraciones")
        ax_acc.set_ylabel("accuracy")
        ax_acc.legend()

        plt.tight_layout()
        plt.show()


class MajorityBaseline:
    """Predictor de clase mayoritaria.

    Tiene la misma interfaz minima (fit/predict_proba) que cualquier otro modelo del
    proyecto, para poder compararlo con `evaluation.compare_models`.
    """

    def fit(self, X, y):
        """Guarda la proporcion de la clase positiva en y.

        Args:
            X: no se usa, solo esta por compatibilidad de interfaz.
            y: target de entrenamiento.

        Returns:
            self.
        """
        self.p_ = float(np.mean(y))
        return self

    def predict_proba(self, X):
        """Devuelve la proporcion de clase positiva de train para cada fila de X.

        Args:
            X: features; solo se usa su cantidad de filas.

        Returns:
            Array 2-D (n, 2) con [1 - p_, p_] repetido en cada fila, misma forma que
            sklearn.
        """
        p = np.full(len(X), self.p_)
        return np.column_stack([1 - p, p])


class BlendModel:
    """Ensamble por promedio ponderado (soft voting) de una logistic y un xgboost YA ENTRENADOS.

    Se auto-contiene la imputacion, asi `predict_proba(X)` recibe el X crudo igual que
    el resto de los modelos del proyecto y devuelve P(f1 gana) en 1-D. No entrena nada
    nuevo, por lo que no agrega leakage: solo combina dos `predict_proba` ya calculados.
    """

    def __init__(self, logit, xgb, medians, w=0.5):
        """Guarda referencias a los dos modelos componentes y el peso del blend.

        Args:
            logit: modelo de regresion logistica, ya entrenado sobre X imputado (sin NaN).
            xgb: modelo (tipicamente `XGBoostModel`), ya entrenado sobre X crudo (NaN nativos).
            medians: medianas de train, usadas para imputar antes de llamar a `logit`.
            w: peso de `logit` en el promedio; xgb recibe peso (1 - w).
        """
        self.logit = logit       # entrenado sobre X imputado (sin NaN)
        self.xgb = xgb           # entrenado sobre X crudo (NaN nativos)
        self.medians = medians   # medianas de train, para imputar la logistic
        self.w = w               # peso de la logistic; (1-w) para xgboost

    @staticmethod
    def _proba_f1(model, X):
        """P(gana f1) en 1-D, sea cual sea la forma que devuelva predict_proba.

        Args:
            model: cualquier modelo con `predict_proba`.
            X: features.

        Returns:
            Array 1-D con P(gana f1).
        """
        p = np.asarray(model.predict_proba(X))
        return p[:, 1] if p.ndim == 2 else p

    def predict_proba(self, X):
        """Promedio ponderado de las probabilidades de `logit` y `xgb`.

        Args:
            X: features crudas (con NaN); se imputan con `self.medians` solo para `logit`.

        Returns:
            Array 1-D con P(gana f1) del blend.
        """
        p_logit = self._proba_f1(self.logit, X.fillna(self.medians))
        p_xgb = self._proba_f1(self.xgb, X)
        return self.w * p_logit + (1.0 - self.w) * p_xgb

    def score(self, X, y):
        """Accuracy y ROC AUC del blend sobre un set dado.

        Args:
            X: features crudas.
            y: target real.

        Returns:
            Dict con "accuracy" y "roc_auc".
        """
        proba = self.predict_proba(X)
        pred = (proba >= 0.5).astype(int)
        return {"accuracy": accuracy_score(y, pred), "roc_auc": roc_auc_score(y, proba)}


def make_train_predict_fn(architecture, xgb_params, target="fighter_1_won"):
    """Fabrica una `train_predict_fn` para `evaluation.walk_forward_predict`, parametrizada por arquitectura.

    La funcion devuelta entrena UNA arquitectura por bloque de walk-forward y calibra
    su proba con isotonic. Misma mecanica para las 4 arquitecturas candidatas de
    `modelo_final.ipynb` (xgboost/logistic/random_forest/blend), con los hiperparametros
    de xgboost ya elegidos (`xgb_params`) -- no se retunea nada aca.

    Args:
        architecture: "xgboost", "logistic", "random_forest" o "blend".
        xgb_params: dict de hiperparametros de XGBoost, usado cuando `architecture` es
            "xgboost" o "blend" (para su componente xgboost).
        target: nombre de la columna target en los DataFrames de walk-forward.

    Returns:
        Una funcion `train_predict_fn(train_df, val_df, pred_df, feats_, seed) -> (p, val_auc)`
        con la firma que espera `evaluation.walk_forward_predict`.
    """
    def train_predict_fn(train_df, val_df, pred_df, feats_, seed):
        """Entrena `architecture` sobre un bloque y devuelve la proba calibrada del bloque de prediccion.

        Args:
            train_df: DataFrame de entrenamiento del bloque.
            val_df: DataFrame de validacion del bloque (para calibrar isotonic).
            pred_df: DataFrame a predecir (out-of-sample del bloque).
            feats_: lista de columnas de features a usar.
            seed: semilla del modelo.

        Returns:
            (p, val_auc): probabilidad calibrada sobre `pred_df` y el AUC sobre `val_df`
            (sin calibrar), tal como lo espera `evaluation.walk_forward_predict`.
        """
        tr = train_df.reindex(columns=feats_, fill_value=0)
        va = val_df.reindex(columns=feats_, fill_value=0)
        pr = pred_df.reindex(columns=feats_, fill_value=0)
        ytr = train_df[target].values
        yva = val_df[target].values
        # imputacion con la mediana de ESTE bloque de train (no la global: seria ver el futuro)
        med = tr.median()

        xgb = None
        if architecture in ("xgboost", "blend"):
            xgb = XGBoostModel(params=xgb_params, seed=seed)
            xgb.fit(tr, ytr, va, yva)

        if architecture == "xgboost":
            proba = lambda frame: xgb.predict_proba(frame)
        elif architecture == "logistic":
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
            m.fit(tr.fillna(med), ytr)
            proba = lambda frame: m.predict_proba(frame.fillna(med))[:, 1]
        elif architecture == "random_forest":
            m = RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=5,
                                       random_state=seed, n_jobs=-1)
            m.fit(tr.fillna(med), ytr)
            proba = lambda frame: m.predict_proba(frame.fillna(med))[:, 1]
        elif architecture == "blend":
            logit_b = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
            logit_b.fit(tr.fillna(med), ytr)
            proba = lambda frame: (0.5 * logit_b.predict_proba(frame.fillna(med))[:, 1]
                                   + 0.5 * xgb.predict_proba(frame))
        else:
            raise ValueError(f"arquitectura desconocida: {architecture}")

        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(proba(va), yva)
        p = iso.transform(proba(pr))
        return p, roc_auc_score(yva, proba(va))
    return train_predict_fn


def save_artifact(path, model, calibrator, features, split_config, oos_predictions):
    """Serializa el artefacto final del proyecto a un .pkl.

    Incluye el modelo elegido, su calibrador isotonico, la lista de features que
    espera, la definicion del split usado para entrenarlo, y las predicciones
    out-of-sample del walk-forward de validacion. `betting.ipynb` y
    `final_evaluation.ipynb` solo leen este archivo, nunca reentrenan.

    Args:
        path: ruta del .pkl de salida.
        model: modelo entrenado (cualquier clase con `predict_proba`).
        calibrator: calibrador ya ajustado (ej. `IsotonicRegression`).
        features: lista de columnas de features que espera el modelo.
        split_config: dict con la definicion del split usado (test_size, seed, etc.).
        oos_predictions: DataFrame con las predicciones out-of-sample del walk-forward.

    Returns:
        El dict del artefacto (el mismo que se serializa).
    """
    artifact = {
        "model": model,
        "calibrator": calibrator,
        "features": list(features),
        "split_config": dict(split_config),
        "oos_predictions": oos_predictions,
    }
    joblib.dump(artifact, path)
    return artifact


def load_artifact(path):
    """Carga un artefacto guardado con `save_artifact`.

    Args:
        path: ruta del .pkl a cargar.

    Returns:
        El dict del artefacto (model, calibrator, features, split_config, oos_predictions).
    """
    return joblib.load(path)
