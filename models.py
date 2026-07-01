import joblib
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

XGB_TUNED = {'max_depth': 4, 'learning_rate': 0.05, 'min_child_weight': 20, 'subsample': 0.5, 'colsample_bytree': 0.7, 'gamma': 1.0, 'reg_alpha': 5.0, 'reg_lambda': 30.0}


class XGBoostModel:
    # entrena un xgboost con early stopping sobre val y guarda el historial de metricas
    # train y val se usan para entrenar y monitorear, test queda guardado intacto

    def __init__(self, params=None, n_estimators=2000, early_stopping_rounds=100, seed=0):
        self.params = params or dict(XGB_TUNED)
        self.n_estimators = n_estimators
        self.early_stopping_rounds = early_stopping_rounds
        self.seed = seed
        self.model = None
        self.history = None

    def fit(self, X_train, y_train, X_val, y_val, X_test=None, y_test=None):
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
        proba = self.model.predict_proba(X)[:, 1]
        pred = (proba >= 0.5).astype(int)
        return {"accuracy": accuracy_score(y, pred), "roc_auc": roc_auc_score(y, proba)}

    def predict_proba(self, X):
        # probabilidad de que gane f1
        return self.model.predict_proba(X)[:, 1]

    def score_selective(self, X, y, confidence=0.6):
        # solo predice las peleas donde la probabilidad supera el umbral de confianza
        # para cualquiera de los dos lados, el resto se skipea y no cuenta en la accuracy
        # coverage es la fraccion de peleas que el modelo se animo a predecir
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
        # tabla de accuracy vs coverage para distintos umbrales de confianza
        import pandas as pd
        return pd.DataFrame([self.score_selective(X, y, c) for c in confidences])
    
    def plot_selective_sweep(self, X, y, confidences=np.linspace(0.5, 0.9, 50)):
        # grafico de accuracy vs coverage para distintos umbrales de confianza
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
        # una sola vez, al cerrar el proyecto
        if self.X_test is None:
            raise RuntimeError("No se paso test en fit()")
        baseline = max(self.y_test.mean(), 1 - self.y_test.mean())
        s = self.score(self.X_test, self.y_test)
        print(f"Baseline (clase mayoritaria): {baseline:.4f}")
        print(f"Accuracy: {s['accuracy']:.4f}")
        print(f"ROC-AUC:  {s['roc_auc']:.4f}")
        return {"baseline": baseline, **s}

    def feature_importance(self, top=15):
        if self.model is None:
            raise RuntimeError("Correr fit() primero")
        import pandas as pd
        imp = pd.Series(self.model.feature_importances_, index=self.model.feature_names_in_)
        return imp.sort_values(ascending=False).head(top)

    def plot_metrics(self):
        # curvas de auc y accuracy por iteracion, train vs val
        # la linea punteada marca el best_iteration que elige el early stopping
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
    # predictor de clase mayoritaria, con la misma interfaz minima (fit/predict_proba)
    # que cualquier otro modelo del proyecto, para poder compararlo con evaluation.compare_models
    def fit(self, X, y):
        self.p_ = float(np.mean(y))
        return self

    def predict_proba(self, X):
        p = np.full(len(X), self.p_)
        return np.column_stack([1 - p, p])


class BlendModel:
    # ensamble por promedio ponderado de probabilidades (soft voting) de dos modelos
    # YA ENTRENADOS: una logistic (sobre X imputado) y un xgboost (sobre X crudo).
    # se auto-contiene la imputacion, asi predict_proba(X) recibe el X CRUDO igual que
    # el resto de los modelos del proyecto y devuelve P(f1 gana) en 1-D.
    # no entrena nada nuevo -> no agrega leakage; solo combina dos predict_proba.

    def __init__(self, logit, xgb, medians, w=0.5):
        self.logit = logit       # entrenado sobre X imputado (sin NaN)
        self.xgb = xgb           # entrenado sobre X crudo (NaN nativos)
        self.medians = medians   # medianas de train, para imputar la logistic
        self.w = w               # peso de la logistic; (1-w) para xgboost

    @staticmethod
    def _proba_f1(model, X):
        # P(gana f1) en 1-D, sea cual sea la forma que devuelva predict_proba
        p = np.asarray(model.predict_proba(X))
        return p[:, 1] if p.ndim == 2 else p

    def predict_proba(self, X):
        p_logit = self._proba_f1(self.logit, X.fillna(self.medians))
        p_xgb = self._proba_f1(self.xgb, X)
        return self.w * p_logit + (1.0 - self.w) * p_xgb

    def score(self, X, y):
        proba = self.predict_proba(X)
        pred = (proba >= 0.5).astype(int)
        return {"accuracy": accuracy_score(y, pred), "roc_auc": roc_auc_score(y, proba)}


def save_artifact(path, model, calibrator, features, split_config, oos_predictions):
    # serializa el artefacto final del proyecto: el modelo elegido, su calibrador
    # isotonico, la lista de features que espera, la definicion del split usado para
    # entrenarlo, y las predicciones out-of-sample del walk-forward de validacion.
    # betting.ipynb y final_evaluation.ipynb solo leen este archivo, nunca reentrenan.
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
    return joblib.load(path)