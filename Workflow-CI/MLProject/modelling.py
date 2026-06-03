"""
modelling.py (MLProject version)
=================================
Versi modelling.py yang kompatibel dengan MLflow Project.
Menerima parameter via argparse agar bisa dipanggil dari MLProject.

Penggunaan manual:
    python modelling.py
    python modelling.py --train_path data/train.csv --n_estimators 200
"""

import os
import argparse
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score, classification_report
)


# ──────────────────────────────────────────────────────────────
# ARGPARSE
# ──────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description='Train Heart Disease Model')
    parser.add_argument('--train_path', type=str,
                        default='heart_disease_preprocessing/heart_disease_preprocessing_train.csv')
    parser.add_argument('--test_path', type=str,
                        default='heart_disease_preprocessing/heart_disease_preprocessing_test.csv')
    parser.add_argument('--n_estimators', type=int, default=100)
    parser.add_argument('--random_state', type=int, default=42)
    return parser.parse_args()


# ──────────────────────────────────────────────────────────────
# LOAD DATA
# ──────────────────────────────────────────────────────────────
def load_data(train_path, test_path):
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError(
            f"❌ File tidak ditemukan!\n"
            f"   Train: {train_path}\n"
            f"   Test : {test_path}"
        )
    train_df = pd.read_csv(train_path)
    test_df  = pd.read_csv(test_path)

    X_train = train_df.drop('condition', axis=1)
    y_train = train_df['condition']
    X_test  = test_df.drop('condition', axis=1)
    y_test  = test_df['condition']

    print(f"✅ Data latih : {X_train.shape}")
    print(f"✅ Data uji   : {X_test.shape}")
    return X_train, X_test, y_train, y_test


# ──────────────────────────────────────────────────────────────
# TRAINING
# ──────────────────────────────────────────────────────────────
def train_model(model, model_name, X_train, X_test, y_train, y_test):
    mlflow.sklearn.autolog()

    with mlflow.start_run(run_name=model_name):
        model.fit(X_train, y_train)

        y_pred      = model.predict(X_test)
        y_pred_prob = model.predict_proba(X_test)[:, 1] \
                      if hasattr(model, 'predict_proba') else None

        acc       = accuracy_score(y_test, y_pred)
        f1        = f1_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall    = recall_score(y_test, y_pred)
        auc       = roc_auc_score(y_test, y_pred_prob) \
                    if y_pred_prob is not None else 0.0

        mlflow.log_metric("test_accuracy",  acc)
        mlflow.log_metric("test_f1_score",  f1)
        mlflow.log_metric("test_precision", precision)
        mlflow.log_metric("test_recall",    recall)
        mlflow.log_metric("test_roc_auc",   auc)

        mlflow.set_tag("model_name", model_name)
        mlflow.set_tag("dataset",    "Heart Disease UCI")
        mlflow.set_tag("author",     "Andi Rafli")

        print(f"\n{'='*50}")
        print(f"  Model   : {model_name}")
        print(f"  Accuracy: {acc:.4f}")
        print(f"  F1 Score: {f1:.4f}")
        print(f"  ROC AUC : {auc:.4f}")
        print(f"{'='*50}")
        print(classification_report(y_test, y_pred,
              target_names=['Tidak Sakit', 'Sakit Jantung']))

        return acc, f1, auc


# ──────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    print("=" * 60)
    print("  MODELLING — Heart Disease UCI (MLflow Autolog)")
    print("=" * 60)

    # MLflow tracking URI — pakai env var jika ada (dari DagsHub/CI)
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
        print(f"🔗 MLflow Tracking URI: {tracking_uri}")
    else:
        mlflow.set_tracking_uri("")
        print("🔗 MLflow Tracking URI: lokal (./mlruns)")

    mlflow.set_experiment("Heart_Disease_Modelling")

    X_train, X_test, y_train, y_test = load_data(args.train_path, args.test_path)

    models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=args.n_estimators,
            random_state=args.random_state
        ),
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            random_state=args.random_state
        ),
    }

    results = {}
    for name, model in models.items():
        print(f"\n🔄 Melatih {name}...")
        acc, f1, auc = train_model(model, name, X_train, X_test, y_train, y_test)
        results[name] = {'accuracy': acc, 'f1': f1, 'auc': auc}

    print("\n" + "=" * 60)
    print("  RINGKASAN HASIL")
    print("=" * 60)
    results_df = pd.DataFrame(results).T.round(4)
    print(results_df.to_string())

    best_model = max(results, key=lambda k: results[k]['accuracy'])
    print(f"\n🏆 Model terbaik: {best_model} "
          f"(accuracy={results[best_model]['accuracy']:.4f})")
    print("\n✅ Selesai!")


if __name__ == '__main__':
    main()
