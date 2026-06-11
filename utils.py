import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _encode_like(X, col, ref_cols):
    dummies = pd.get_dummies(X[col], prefix=col, drop_first=True)
    dummies = dummies.reindex(columns=ref_cols, fill_value=0)
    return pd.concat([X.drop(columns=col), dummies], axis=1)


def temporal_split_raw(df, eval_size=0.1, test_size=0.1, date_col="event_date"):
    df = df.sort_values(date_col).reset_index(drop=True)
    n = len(df)

    eval_idx = int(n * (1 - test_size - eval_size))
    test_idx = int(n * (1 - test_size))
    eval_date = df.iloc[eval_idx][date_col]
    test_date = df.iloc[test_idx][date_col]

    train = df[df[date_col] < eval_date].reset_index(drop=True)
    eval_ = df[(df[date_col] >= eval_date) & (df[date_col] < test_date)].reset_index(drop=True)
    test = df[df[date_col] >= test_date].reset_index(drop=True)

    print(f"Eval cutoff: {pd.to_datetime(eval_date).date()}")
    print(f"Test cutoff: {pd.to_datetime(test_date).date()}")
    print(f"Train: {len(train):,} peleas  ({len(train)/n*100:.1f}%)")
    print(f"Eval:  {len(eval_):,} peleas  ({len(eval_)/n*100:.1f}%)")
    print(f"Test:  {len(test):,} peleas  ({len(test)/n*100:.1f}%)")

    return train, eval_, test


def to_features(train, eval_, test, date_col="event_date", target="fighter_1_won", drop_cols=None):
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
        print(f"Encoding categoricas: {cat_cols}")
        for col in cat_cols:
            ref = pd.get_dummies(X_train[col], prefix=col, drop_first=True).columns
            X_train = _encode_like(X_train, col, ref)
            X_eval = _encode_like(X_eval, col, ref)
            X_test = _encode_like(X_test, col, ref)

    X_train = X_train.apply(pd.to_numeric, errors="coerce")
    X_eval = X_eval.apply(pd.to_numeric, errors="coerce")
    X_test = X_test.apply(pd.to_numeric, errors="coerce")

    print(f"Features: {X_train.shape[1]}")
    return X_train, X_eval, X_test, y_train, y_eval, y_test


def temporal_split(df, eval_size=0.1, test_size=0.1, date_col="event_date", target="fighter_1_won", drop_cols=None):
    train, eval_, test = temporal_split_raw(df, eval_size=eval_size, test_size=test_size, date_col=date_col)
    return to_features(train, eval_, test, date_col=date_col, target=target, drop_cols=drop_cols)

def normalize_features(X_train, X_test):
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        mean = X_train[col].mean()
        std = X_train[col].std()
        if std > 0:
            X_train[col] = (X_train[col] - mean) / std
            X_test[col] = (X_test[col] - mean) / std
    return None

def balance_dataset(df, target="fighter_1_won"):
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
