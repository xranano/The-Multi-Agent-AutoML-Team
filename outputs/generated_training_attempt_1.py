import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

# Paths (must match exactly)
DATA_PATH = "/Users/xranano/Desktop/KIU/semester 6/LLM /The Multi-Agent AutoML Team/outputs/engineered_data.csv"
METRICS_PATH = "/Users/xranano/Desktop/KIU/semester 6/LLM /The Multi-Agent AutoML Team/outputs/final_metrics.json"

RANDOM_STATE = 42


def load_data(path):
    df = pd.read_csv(path)
    return df


def evaluate_model(model, X_test, y_test):
    proba = model.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)
    acc = float(accuracy_score(y_test, preds))
    f1 = float(f1_score(y_test, preds))
    try:
        roc = float(roc_auc_score(y_test, proba))
    except Exception:
        roc = None
    return {"accuracy": acc, "f1": f1, "roc_auc": roc}


def detect_leakage_candidates(df_X, y_encoded, suspect_names=None,
                              corr_thresh=0.95, single_feature_auc_thresh=0.99):
    if suspect_names is None:
        suspect_names = []
    candidates = set()

    # 1) explicit suspects (common post-outcome features)
    for c in suspect_names:
        if c in df_X.columns:
            candidates.add(c)

    # 2) very high Pearson correlation with target (numeric)
    for col in df_X.columns:
        try:
            if df_X[col].nunique() <= 1:
                continue
            corr = abs(df_X[col].corr(y_encoded))
            if pd.notnull(corr) and corr >= corr_thresh:
                candidates.add(col)
        except Exception:
            continue

    # 3) Single-feature ROC-AUC extremely high
    for col in df_X.columns:
        if df_X[col].nunique() <= 1:
            continue
        try:
            auc = roc_auc_score(y_encoded, df_X[col])
            if auc >= single_feature_auc_thresh or (1 - auc) >= single_feature_auc_thresh:
                candidates.add(col)
        except Exception:
            # skip columns that cause errors (e.g., constant)
            continue

    return sorted(list(candidates))


def train_xgb(X_train, y_train, X_val, y_val, params=None):
    if params is None:
        params = {}
    # Ensure early stopping and eval_metric are constructor args for xgboost >=2.0
    # Set reasonable defaults; these won't be passed to .fit()
    default_params = dict(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        use_label_encoder=False,
        early_stopping_rounds=50,
        eval_metric="auc",
        verbosity=0,
        random_state=RANDOM_STATE,
    )
    # Merge and override defaults with provided params
    xgb_params = {**default_params, **params}
    model = XGBClassifier(**xgb_params)
    # Pass validation set via eval_set so early stopping can operate
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    return model


def main():
    df = load_data(DATA_PATH)

    target_col = "placement_status"
    if target_col not in df.columns:
        raise ValueError(f"Target column {target_col} not found in data.")

    # Encode target
    le = LabelEncoder()
    y = le.fit_transform(df[target_col].astype(str))
    X = df.drop(columns=[target_col])

    # Initial train/val/test split (stratified)
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2, stratify=y_train_full, random_state=RANDOM_STATE
    )

    # Train initial model
    model = train_xgb(X_train, y_train, X_val, y_val)

    # Evaluate on held-out test
    metrics = evaluate_model(model, X_test, y_test)
    metrics["n_features"] = X.shape[1]
    metrics["dropped_features"] = []

    # If metrics implausibly perfect, attempt to detect and remove leaked features
    suspicious = False
    if metrics["accuracy"] is not None and metrics["accuracy"] >= 0.995:
        suspicious = True
    if metrics["f1"] is not None and metrics["f1"] >= 0.995:
        suspicious = True
    if metrics["roc_auc"] is not None and metrics["roc_auc"] >= 0.99:
        suspicious = True

    if suspicious:
        # Define a small set of commonly post-outcome columns to check/remove if present
        common_post_outcome = [
            "offer_count",
            "salary_lpa",
            "joining_delay_months",
            # If there are obvious composite columns that mix outcome info, include them
            "GitHub_repos_product_development_projects_count",
        ]

        leaked = detect_leakage_candidates(
            df_X=X_train,
            y_encoded=y_train,
            suspect_names=common_post_outcome,
            corr_thresh=0.95,
            single_feature_auc_thresh=0.99,
        )

        # If nothing detected at very strict thresholds, try relaxed thresholds
        if len(leaked) == 0:
            leaked = detect_leakage_candidates(
                df_X=X_train,
                y_encoded=y_train,
                suspect_names=common_post_outcome,
                corr_thresh=0.90,
                single_feature_auc_thresh=0.995,
            )

        # Drop detected leaked features and retrain if any found
        if len(leaked) > 0:
            X_reduced = X.drop(columns=leaked)
            X_train_full_r, X_test_r, y_train_full_r, y_test_r = train_test_split(
                X_reduced, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
            )
            X_train_r, X_val_r, y_train_r, y_val_r = train_test_split(
                X_train_full_r, y_train_full_r, test_size=0.2, stratify=y_train_full_r, random_state=RANDOM_STATE
            )

            model_r = train_xgb(X_train_r, y_train_r, X_val_r, y_val_r)

            metrics_r = evaluate_model(model_r, X_test_r, y_test_r)
            metrics_r["n_features"] = X_reduced.shape[1]
            metrics_r["dropped_features"] = leaked

            # Use the retrained metrics as final
            metrics = metrics_r
        else:
            # No leaked features found; still include information that we suspected leakage but found none
            metrics["leakage_suspected_but_none_found"] = True
            metrics["dropped_features"] = []

    # Add mapping of label encoder classes for reproducibility
    metrics["label_classes"] = list(map(str, le.classes_.tolist()))

    # Save metrics JSON using pathlib.Path.write_text (explicit requirement)
    Path(METRICS_PATH).write_text(json.dumps(metrics, indent=2))

    # Also print metrics for quick feedback if running interactively
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()