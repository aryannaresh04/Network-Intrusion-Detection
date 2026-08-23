"""
Train the Network Intrusion / Traffic Anomaly Detector model.

Two models are trained, mirroring a real SOC's layered detection approach:
  1. RandomForestClassifier  -> supervised, multi-class (normal/dos/probe/r2l/u2r).
     This is the primary classifier the /predict endpoint uses, and it's
     explainable via feature_importances_ (good talking point: SOC analysts
     need to know WHY something was flagged, not just that it was).
  2. IsolationForest         -> unsupervised anomaly detector trained only on
     'normal' traffic. Flags things that don't look like anything the
     supervised model was trained on -- i.e. a zero-day / novel-attack safety
     net. Its anomaly_score feeds into the severity calculation alongside the
     classifier's confidence.

Run:  python3 train_model.py
Outputs (into ./model/):
  rf_classifier.joblib, iso_forest.joblib, scaler.joblib,
  encoders.joblib (service/flag/protocol category lists), metrics.json
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from columns import COLUMN_NAMES, CATEGORICAL_COLS, ATTACK_CATEGORY_MAP, ATTACK_CATEGORIES

DATA_DIR = Path(__file__).parent / "data"
MODEL_DIR = Path(__file__).parent / "model"
MODEL_DIR.mkdir(exist_ok=True)


def load_split(filename):
    df = pd.read_csv(DATA_DIR / filename, names=COLUMN_NAMES)
    df["attack_category"] = df["label"].map(ATTACK_CATEGORY_MAP)
    # Every label in both NSL-KDD splits is covered by the map today. If a new
    # one ever appears, fail loudly: silently bucketing it (the previous
    # behaviour was .fillna("dos")) would corrupt the ground truth these
    # metrics are computed against, and nothing downstream would notice.
    unmapped = sorted(df.loc[df["attack_category"].isna(), "label"].unique())
    if unmapped:
        raise ValueError(
            f"{filename}: labels missing from ATTACK_CATEGORY_MAP: {unmapped}. "
            "Add them to columns.py before training."
        )
    df = df.drop(columns=["label", "difficulty"])
    return df


def one_hot_align(train_df, test_df, categorical_cols):
    """One-hot encode categorical cols, aligning columns between train/test
    (test set has a couple of 'service' values never seen in train)."""
    combined = pd.concat([train_df, test_df], keys=["train", "test"])
    combined = pd.get_dummies(combined, columns=categorical_cols)
    train_enc = combined.xs("train")
    test_enc = combined.xs("test")
    return train_enc, test_enc


def main():
    t0 = time.time()
    print("Loading NSL-KDD train/test splits...")
    train_df = load_split("KDDTrain+.txt")
    test_df = load_split("KDDTest+.txt")
    print(f"  train: {len(train_df):,} rows | test: {len(test_df):,} rows")

    train_enc, test_enc = one_hot_align(train_df, test_df, CATEGORICAL_COLS)

    feature_cols = [c for c in train_enc.columns if c != "attack_category"]
    X_train, y_train = train_enc[feature_cols], train_enc["attack_category"]
    X_test, y_test = test_enc[feature_cols], test_enc["attack_category"]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("Training RandomForestClassifier (multi-class: normal/dos/probe/r2l/u2r)...")
    clf = RandomForestClassifier(
        n_estimators=200, max_depth=None, n_jobs=-1, random_state=42,
        class_weight="balanced",  # NSL-KDD is heavily imbalanced (u2r has ~50 samples)
    )
    clf.fit(X_train_scaled, y_train)

    y_pred = clf.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=ATTACK_CATEGORIES).tolist()

    print(f"  accuracy={acc:.4f}  macro_f1={macro_f1:.4f}")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("Training IsolationForest (unsupervised anomaly / zero-day net) on normal traffic only...")
    normal_mask = y_train == "normal"
    iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=42, n_jobs=-1)
    iso.fit(X_train_scaled[normal_mask.values])

    # sanity check: iso forest should flag most attack traffic as anomalous
    iso_pred_test = iso.predict(X_test_scaled)  # -1 = anomaly, 1 = normal-like
    attack_mask_test = (y_test != "normal").values
    iso_recall_on_attacks = float((iso_pred_test[attack_mask_test] == -1).mean())
    print(f"  IsolationForest catches {iso_recall_on_attacks:.1%} of true attack traffic as anomalous")

    top_features = sorted(
        zip(feature_cols, clf.feature_importances_), key=lambda x: -x[1]
    )[:15]

    joblib.dump(clf, MODEL_DIR / "rf_classifier.joblib")
    joblib.dump(iso, MODEL_DIR / "iso_forest.joblib")
    joblib.dump(scaler, MODEL_DIR / "scaler.joblib")
    joblib.dump({"feature_cols": feature_cols}, MODEL_DIR / "encoders.joblib")

    metrics = {
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "classification_report": report,
        "confusion_matrix": {"labels": ATTACK_CATEGORIES, "matrix": cm},
        "isolation_forest_attack_recall": iso_recall_on_attacks,
        "top_features": [{"feature": f, "importance": round(float(imp), 5)} for f, imp in top_features],
    }
    with open(MODEL_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved model artifacts to {MODEL_DIR}/  ({time.time() - t0:.1f}s total)")


if __name__ == "__main__":
    main()
