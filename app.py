from pathlib import Path
from datetime import datetime
import csv
import io
import json
import sqlite3

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request, Response

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "heart_disease_pipeline.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
INSTANCE = ROOT / "instance"
INSTANCE.mkdir(exist_ok=True)
DB_PATH = INSTANCE / "cardioai.db"

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]
FIELD_LABELS = {
    "age": "Age", "sex": "Sex code", "cp": "Chest pain type",
    "trestbps": "Resting blood pressure", "chol": "Serum cholesterol",
    "fbs": "Fasting blood sugar", "restecg": "Resting ECG",
    "thalach": "Maximum heart rate", "exang": "Exercise-induced angina",
    "oldpeak": "ST depression (oldpeak)", "slope": "ST segment slope",
    "ca": "Major vessels", "thal": "Thalassemia code"
}


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS assessments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                patient_name TEXT NOT NULL,
                age INTEGER NOT NULL,
                prediction INTEGER NOT NULL,
                probability REAL NOT NULL,
                model_name TEXT NOT NULL,
                inputs_json TEXT NOT NULL
            )
        """)
        conn.commit()


def load_bundle():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def read_metrics():
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text())
    return None


def explain_prediction(inputs, bundle, probability, prediction):
    """Transparent, rule-based summary of inputs plus global model importance.
    This is not SHAP and does not claim causal attribution.
    """
    notes = []
    if inputs["age"] >= 55:
        notes.append("Age is in a range often associated with higher population-level cardiovascular risk.")
    if inputs["trestbps"] >= 140:
        notes.append("The entered resting blood pressure is elevated relative to common adult reference thresholds.")
    if inputs["chol"] >= 240:
        notes.append("The entered cholesterol value is in a high range by commonly used total-cholesterol categories.")
    if inputs["exang"] == 1:
        notes.append("Exercise-induced angina is marked as present in the submitted dataset field.")
    if inputs["cp"] in (3, 4):
        notes.append("The selected chest-pain code is one of the coded categories in the source dataset.")
    if inputs["oldpeak"] >= 2:
        notes.append("The entered ST-depression (oldpeak) value is comparatively higher within the input scale.")
    if not notes:
        notes.append("No simple threshold-based flags were identified in the submitted values. This does not rule out disease.")

    top = (bundle or {}).get("feature_importance", [])[:5]
    top_labels = [FIELD_LABELS.get(x["feature"], x["feature"]) for x in top]
    label = "positive" if prediction == 1 else "negative"
    return {
        "summary": (
            f"The selected model returned a {label} classification. "
            "The probability shown is the model's estimated positive-class probability, "
            "not a validated personal medical-risk percentage."
        ),
        "input_observations": notes,
        "globally_influential_features": top_labels,
        "method_note": "Input observations are educational rules; global feature importance describes the model overall, not the cause of this individual result."
    }


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/api/status")
def status():
    return jsonify({
        "model_ready": MODEL_PATH.exists(),
        "metrics_ready": METRICS_PATH.exists(),
        "message": "Ready" if MODEL_PATH.exists() else "Model not trained. Run python train_model.py."
    })


@app.get("/api/metrics")
def metrics():
    data = read_metrics()
    if not data:
        return jsonify({"error": "Model metrics not found. Run python train_model.py first."}), 404
    return jsonify(data)


@app.post("/api/predict")
def predict():
    bundle = load_bundle()
    if bundle is None:
        return jsonify({"error": "Model is not trained. Run python train_model.py first."}), 503

    payload = request.get_json(silent=True) or {}
    patient_name = str(payload.get("patient_name", "Guest")).strip()[:80] or "Guest"
    try:
        values = {key: float(payload[key]) for key in FEATURES}
        if any(pd.isna(v) for v in values.values()):
            raise ValueError("All clinical input fields are required.")
        if not (1 <= values["age"] <= 100): raise ValueError("Age must be between 1 and 100.")
        if not (50 <= values["trestbps"] <= 250): raise ValueError("Resting blood pressure must be between 50 and 250.")
        if not (50 <= values["chol"] <= 700): raise ValueError("Cholesterol must be between 50 and 700.")
        if not (50 <= values["thalach"] <= 250): raise ValueError("Maximum heart rate must be between 50 and 250.")
        if not (0 <= values["oldpeak"] <= 10): raise ValueError("Oldpeak must be between 0 and 10.")
        for key, allowed in {
            "sex": [0, 1], "cp": [1, 2, 3, 4], "fbs": [0, 1],
            "restecg": [0, 1, 2], "exang": [0, 1], "slope": [1, 2, 3],
            "ca": [0, 1, 2, 3], "thal": [3, 6, 7]
        }.items():
            if values[key] not in allowed:
                raise ValueError(f"Invalid value for {FIELD_LABELS[key]}.")
        frame = pd.DataFrame([[values[k] for k in FEATURES]], columns=FEATURES)
        prediction = int(bundle["pipeline"].predict(frame)[0])
        probability = float(bundle["pipeline"].predict_proba(frame)[0][1])
        explanation = explain_prediction(values, bundle, probability, prediction)
        created_at = datetime.now().isoformat(timespec="seconds")
        with sqlite3.connect(DB_PATH) as conn:
            cur = conn.execute(
                """INSERT INTO assessments
                (created_at, patient_name, age, prediction, probability, model_name, inputs_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (created_at, patient_name, int(values["age"]), prediction, probability,
                 bundle["model_name"], json.dumps(values))
            )
            assessment_id = cur.lastrowid
            conn.commit()
        return jsonify({
            "id": assessment_id, "created_at": created_at,
            "patient_name": patient_name, "prediction": prediction,
            "prediction_label": "Disease signal detected by model" if prediction else "No disease signal detected by model",
            "probability": round(probability, 4),
            "model_name": bundle["model_name"],
            "metrics": bundle.get("metrics", {}),
            "explanation": explanation,
            "disclaimer": "Educational output only. Not a diagnosis, clinical risk score, or substitute for medical care."
        })
    except KeyError as exc:
        return jsonify({"error": f"Missing input field: {exc.args[0]}"}), 400
    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.get("/api/history")
def history():
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, created_at, patient_name, age, prediction, probability, model_name "
            "FROM assessments ORDER BY id DESC LIMIT 100"
        ).fetchall()
    return jsonify([dict(row) for row in rows])


@app.get("/api/history.csv")
def history_csv():
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT id, created_at, patient_name, age, prediction, probability, model_name "
            "FROM assessments ORDER BY id DESC"
        ).fetchall()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["ID", "Created at", "Patient", "Age", "Prediction (0/1)", "Model probability", "Model"])
    writer.writerows(rows)
    return Response(
        output.getvalue(), mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=cardioai_history.csv"}
    )


@app.get("/api/overview")
def overview():
    with sqlite3.connect(DB_PATH) as conn:
        total, positive, negative = conn.execute(
            """SELECT COUNT(*), COALESCE(SUM(prediction=1),0),
               COALESCE(SUM(prediction=0),0) FROM assessments"""
        ).fetchone()
    return jsonify({"total": total, "positive": positive, "negative": negative})


if __name__ == "__main__":
    init_db()
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
else:
    init_db()
