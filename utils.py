"""
utils.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, roc_auc_score, classification_report, confusion_matrix, RocCurveDisplay)


def temporal_split(df, test_size=0.2, date_col="event_date",
                   target="fighter_1_won", drop_cols=None):
    df = df.sort_values(date_col).reset_index(drop=True)

    cutoff_idx  = int(len(df) * (1 - test_size))
    cutoff_date = df.iloc[cutoff_idx][date_col]

    train = df[df[date_col] < cutoff_date]
    test  = df[df[date_col] >= cutoff_date]

    print(f"Cutoff: {pd.to_datetime(cutoff_date).date()}")
    print(f"Train: {len(train):,} peleas  ({len(train)/len(df)*100:.1f}%)")
    print(f"Test:  {len(test):,} peleas  ({len(test)/len(df)*100:.1f}%)")

    default_drop = [
        date_col, target, "fight_id", "event_id", "event_name",
        "fighter_1_id", "fighter_2_id", "f1_name", "f2_name",
        "f1_dob", "f2_dob", "f1_stance", "f2_stance",
        "winner", "result", "result_details", "finish_round",
        "finish_time", "total_fight_seconds",
        "ko_win", "sub_win", "decision_win", "draw", "no_contest",
        "referee", "event_city", "event_country",
    ]
    drop_cols = list(set(default_drop + (drop_cols or [])))
    drop_cols  = [c for c in drop_cols if c in df.columns]
    feature_cols = [c for c in df.columns if c not in drop_cols]

    X_train = train[feature_cols].copy()
    X_test  = test[feature_cols].copy()
    y_train = train[target]
    y_test  = test[target]

    cat_cols = [c for c in feature_cols if X_train[c].dtype == "object"]
    if cat_cols:
        print(f"Encoding categoricas: {cat_cols}")
        for col in cat_cols:
            dummies_train = pd.get_dummies(X_train[col], prefix=col, drop_first=True)
            dummies_test  = pd.get_dummies(X_test[col],  prefix=col, drop_first=True)
            dummies_test  = dummies_test.reindex(columns=dummies_train.columns, fill_value=0)
            X_train = pd.concat([X_train.drop(columns=col), dummies_train], axis=1)
            X_test  = pd.concat([X_test.drop(columns=col),  dummies_test],  axis=1)

    X_train = X_train.apply(pd.to_numeric, errors="coerce")
    X_test  = X_test.apply(pd.to_numeric, errors="coerce")

    print(f"Features: {X_train.shape[1]}")
    return X_train, X_test, y_train, y_test


def run_xgboost(X_train, X_test, y_train, y_test, params=None):
    default_params = {
        "n_estimators": 200,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "eval_metric": "logloss",
        "random_state": 42,
        "n_jobs": -1,
    }
    if params:
        default_params.update(params)

    model = XGBClassifier(**default_params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_test, y_test)],
        verbose=False,
    )

    y_pred = model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "auc": roc_auc_score(y_test, y_pred_prob),
    }

    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"ROC AUC  : {metrics['auc']:.4f}")
    print(classification_report(y_test, y_pred, target_names=["F2 gana", "F1 gana"]))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    results = model.evals_result()
    axes[0].plot(results["validation_0"]["logloss"], label="Train", color="#7ba8e0")
    axes[0].plot(results["validation_1"]["logloss"], label="Test",  color="#e07b7b")
    axes[0].set_title("Log-loss por iteracion")
    axes[0].set_xlabel("Iteracion")
    axes[0].set_ylabel("Log-loss")
    axes[0].legend()

    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[1],
                xticklabels=["F2 gana", "F1 gana"],
                yticklabels=["F2 gana", "F1 gana"])
    axes[1].set_title("Matriz de confusion")
    axes[1].set_ylabel("Real")
    axes[1].set_xlabel("Predicho")

    RocCurveDisplay.from_predictions(y_test, y_pred_prob, ax=axes[2],
                                     color="#7ba8e0", name="XGBoost")
    axes[2].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[2].set_title("Curva ROC")

    plt.tight_layout()
    plt.show()

    feat_imp = pd.Series(model.feature_importances_, index=X_train.columns)
    feat_imp = feat_imp.sort_values(ascending=False).head(20)

    fig, ax = plt.subplots(figsize=(10, 6))
    feat_imp[::-1].plot.barh(ax=ax, color="#7ba8e0")
    ax.set_title("Top 20 features por importancia")
    ax.set_xlabel("Importancia")
    plt.tight_layout()
    plt.show()

    return model, metrics