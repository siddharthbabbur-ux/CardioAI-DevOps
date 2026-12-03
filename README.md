# CardioAI — Heart Disease Prediction & Analysis

A local educational web application built with Flask, SQLite, scikit-learn, HTML, CSS and JavaScript. It compares Logistic Regression, Decision Tree and Random Forest, selects the best model by held-out F1-score, and provides a local assessment history.

> **Medical limitation:** This is an academic demonstration, not a medical device. A model output is not a diagnosis, a validated personal risk score, or a disease stage. Seek professional medical care for health concerns.

## Quick start (Windows)

1. Extract the complete ZIP to a normal folder (for example `C:\\Users\\YourName\\Desktop\\CardioAI_WebApp`).
2. Install **Python 3.10–3.12** from python.org. During installation, enable **Add Python to PATH**.
3. Double-click **`START_CARDIOAI.bat`**.
4. On the first run, the launcher creates `.venv`, installs packages, downloads the Cleveland dataset, trains the model, and starts Flask.
5. Open **http://127.0.0.1:5000**. Keep the black terminal window open while using the app.

The first run needs an internet connection to download Python packages and the public UCI Cleveland dataset. Later launches reuse the virtual environment and trained model.

## Manual setup (PowerShell)

Open PowerShell in the `CardioAI_WebApp` folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python train_model.py
python app.py
```

If script activation is blocked:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Then visit `http://127.0.0.1:5000`.

## Project structure

```text
CardioAI_WebApp/
├── app.py
├── train_model.py
├── START_CARDIOAI.bat
├── requirements.txt
├── README.md
├── data/       # dataset downloaded on first training
├── models/     # trained model and evaluation metrics
├── instance/   # SQLite assessment history
├── templates/
│   └── index.html
└── static/
    ├── css/style.css
    └── js/app.js
```

`data/`, `models/`, and `instance/` are created automatically when needed.

## What the application does

- **Overview:** assessment totals, recent records, and model evaluation metrics.
- **New assessment:** accepts the 13 Cleveland dataset features and returns a binary model classification and model-estimated positive-class probability.
- **AI-assisted explanation:** lists simple input observations and globally influential model features. This is not SHAP and does not attribute the individual prediction to a cause.
- **Patient history:** saves records in a local SQLite database and exports CSV.
- **Model analytics:** compares algorithms and shows the selected model's confusion matrix and feature importance.
- **Heart health guide:** general educational information.

## Dataset and training

The training script uses the Cleveland subset of the UCI Heart Disease dataset (303 records; 13 predictors plus the target). It tries a local copy first, then the UCI source and public mirrors. The original target values 1–4 are grouped as positive (1), while 0 is negative (0). Missing predictor values are imputed inside each model pipeline.

The app evaluates Logistic Regression, Decision Tree and Random Forest using one stratified 80/20 train/test split. The selected pipeline and metrics are saved under `models/`. Reported metrics are specific to this small historical dataset and split; they are not evidence of clinical accuracy.

If the automatic download fails, manually download the UCI file `processed.cleveland.data` and place it at:

```text
CardioAI_WebApp/data/processed.cleveland.data
```

Then run `python train_model.py` again from the project folder.

## Troubleshooting

- **`python` or `py` is not recognized:** install Python 3.10–3.12 and enable Add Python to PATH, then reopen the terminal.
- **PowerShell says running scripts is disabled:** use the process-scoped execution-policy command above, or use `START_CARDIOAI.bat`.
- **`No module named flask` (or another package):** activate `.venv` and run `python -m pip install -r requirements.txt`.
- **Model not trained:** run `python train_model.py`. The first training requires internet unless the dataset is already in `data/`.
- **Port 5000 is already in use:** close the other application using port 5000, then run the project again.
- **Browser says the site cannot be reached:** make sure the terminal shows Flask running and that you opened `http://127.0.0.1:5000`, not the HTML file directly.

## Retraining

To compare fresh models again, activate `.venv` and run `python train_model.py`. This replaces the saved model and metrics.
