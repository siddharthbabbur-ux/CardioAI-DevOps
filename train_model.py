"""
Train and evaluate the CardioAI binary classifier.
Run from this directory: python train_model.py
The script first uses data/cleveland_heart_disease.csv if present, then tries
the official UCI archive and public raw mirrors.
"""
from pathlib import Path
import io
import json
import zipfile
import requests
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
]
FEATURES = COLUMNS[:-1]
DATA_URLS = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
    "https://raw.githubusercontent.com/StatQuest/logistic_regression_demo/master/processed.cleveland.data",
    "https://raw.githubusercontent.com/tomepedrogit/UCI-Heart-Disease-Dataset/main/processed.cleveland.data",
]

def download_dataset():
    errors = []
    session = requests.Session()
    session.headers.update({"User-Agent": "CardioAI-Student-Project/1.0"})
    for url in DATA_URLS:
        try:
            response = session.get(url, timeout=25)
            response.raise_for_status()
            frame = pd.read_csv(io.StringIO(response.text), names=COLUMNS,
                                na_values="?", skipinitialspace=True)
            if len(frame) >= 200 and len(frame.columns) == 14:
                return frame
            errors.append(f"{url}: downloaded file did not look like the Cleveland dataset")
        except Exception as exc:
            errors.append(f"{url}: {exc}")
    raise RuntimeError(
        "Could not download the Cleveland dataset. Check your internet connection, "
        "or manually place processed.cleveland.data at data/processed.cleveland.data.\n"
        + "\n".join(errors)
    )

def load_dataset():
    local_csv = DATA_DIR / "cleveland_heart_disease.csv"
    raw_file = DATA_DIR / "processed.cleveland.data"
    if local_csv.exists():
        df = pd.read_csv(local_csv, na_values="?")
        if set(COLUMNS).issubset(df.columns):
            return df[COLUMNS].copy()
    if raw_file.exists():
        return pd.read_csv(raw_file, names=COLUMNS, na_values="?", skipinitialspace=True)
    print("Dataset not found locally. Downloading from UCI / public mirrors...")
    df = download_dataset()
    df.to_csv(raw_file, index=False, header=False)
    return df

def main():
    df = load_dataset()
    for col in COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["target"]).copy()
    df["target"] = (df["target"] > 0).astype(int)
    if len(df) < 100 or df["target"].nunique() != 2:
        raise SystemExit("Dataset is incomplete or does not contain both target classes.")
    df.to_csv(DATA_DIR / "cleveland_heart_disease.csv", index=False)

    X, y = df[FEATURES], df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=4, min_samples_leaf=4, random_state=42, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, random_state=42,
            class_weight="balanced_subsample", n_jobs=-1
        ),
    }
    results, trained = [], {}
    for name, classifier in classifiers.items():
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", classifier),
        ])
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        prob = pipeline.predict_proba(X_test)[:, 1]
        row = {
            "model": name,
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, prob)), 4),
        }
        results.append(row)
        trained[name] = (pipeline, pred)
        print(f"{name}: accuracy={row['accuracy']:.3f} | F1={row['f1']:.3f}")

    best_row = max(results, key=lambda row: (row["f1"], row["recall"]))
    best_name = best_row["model"]
    best_pipeline, best_pred = trained[best_name]
    classifier = best_pipeline.named_steps["classifier"]
    importances = (classifier.feature_importances_ if hasattr(classifier, "feature_importances_")
                   else abs(classifier.coef_[0]) if hasattr(classifier, "coef_")
                   else [0.0] * len(FEATURES))
    feature_importance = sorted(
        [{"feature": feature, "importance": round(float(value), 5)}
         for feature, value in zip(FEATURES, importances)],
        key=lambda item: item["importance"], reverse=True
    )
    bundle = {
        "pipeline": best_pipeline, "model_name": best_name, "features": FEATURES,
        "feature_importance": feature_importance, "metrics": best_row,
        "trained_rows": int(len(X_train)), "test_rows": int(len(X_test)),
        "dataset_rows": int(len(df)),
        "target_definition": "0 = no disease; 1 = original target 1, 2, 3, or 4",
    }
    joblib.dump(bundle, MODEL_DIR / "heart_disease_pipeline.joblib")
    metrics = {
        "selected_model": best_name, "selected_metrics": best_row,
        "comparison": results, "confusion_matrix": confusion_matrix(y_test, best_pred).tolist(),
        "classification_report": classification_report(
            y_test, best_pred, output_dict=True, zero_division=0
        ),
        "feature_importance": feature_importance, "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
        "note": "Metrics are from one stratified hold-out split; not clinical validation.",
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nTraining complete. Selected model: {best_name}")
    print("Created models/heart_disease_pipeline.joblib and models/metrics.json")

if __name__ == "__main__":
    main()
