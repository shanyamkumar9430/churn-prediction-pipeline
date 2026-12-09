"""Churn prediction pipeline.

Problem: will a telecom customer leave (churn) or stay?
The data is synthetic — generated with a fixed random seed so
results are repeatable — because the point of this project is
the pipeline, not a real customer dataset.

Features:
- tenure (months with the company)
- monthly_charges (bill per month)
- total_charges (tenure x monthly charges, roughly)
- contract (month-to-month, one year, two year)
- internet_service (DSL, fiber optic, no internet)

The pipeline handles numbers and categories differently:
numbers are scaled, categories are one-hot encoded, then the
classifier is trained. That is what a real ML pipeline does.
"""

import os

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = ["tenure", "monthly_charges", "total_charges"]
CATEGORICAL_FEATURES = ["contract", "internet_service"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Real Telco Customer Churn data (IBM, public mirror on GitHub).
# Same file name in the repo: data/telco_churn.csv
REAL_DATA_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "telco_churn.csv"
)


def load_real_data(csv_path=REAL_DATA_PATH):
    """Load the real Telco churn CSV and map it to our columns.

    The real file uses MonthlyCharges / TotalCharges / Contract /
    InternetService / Churn (Yes/No). We rename them to the same
    names the synthetic data uses, so the same pipeline works.
    11 rows have a blank TotalCharges (tenure 0) — those are dropped.
    """
    raw = pd.read_csv(csv_path)
    data = pd.DataFrame(
        {
            "tenure": raw["tenure"],
            "monthly_charges": raw["MonthlyCharges"],
            "total_charges": pd.to_numeric(raw["TotalCharges"], errors="coerce"),
            "contract": raw["Contract"].str.lower(),
            "internet_service": raw["InternetService"].replace(
                {"No": "no internet", "Fiber optic": "fiber optic"}
            ),
            "churn": (raw["Churn"] == "Yes").astype(int),
        }
    )
    return data.dropna().reset_index(drop=True)


def generate_data(n=1000, random_state=42):
    """Create a synthetic churn dataset with 1,000 customers.

    Churn is more likely for short-tenure, month-to-month,
    fiber-optic customers with high monthly charges — the same
    pattern seen in the well-known Telco churn dataset.
    """
    rng = np.random.default_rng(random_state)
    tenure = rng.integers(1, 73, size=n)
    monthly_charges = rng.uniform(20, 120, size=n).round(2)
    total_charges = (tenure * monthly_charges).round(2)
    contract = rng.choice(
        ["month-to-month", "one year", "two year"],
        size=n, p=[0.5, 0.25, 0.25],
    )
    internet_service = rng.choice(
        ["DSL", "fiber optic", "no internet"],
        size=n, p=[0.35, 0.45, 0.20],
    )
    # A simple score: higher score = more likely to churn.
    score = (
        -0.04 * tenure
        + 0.02 * monthly_charges
        + (contract == "month-to-month") * 1.2
        + (internet_service == "fiber optic") * 0.5
        + rng.normal(0, 1, size=n)
    )
    churn = (score > 1.0).astype(int)
    return pd.DataFrame(
        {
            "tenure": tenure,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "contract": contract,
            "internet_service": internet_service,
            "churn": churn,
        }
    )


def build_pipeline(classifier):
    """Build a full pipeline: preprocessing + classifier."""
    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline([("preprocess", preprocessor), ("clf", classifier)])


def evaluate(model, x_test, y_test):
    """Return accuracy, precision and recall for a trained model."""
    predictions = model.predict(x_test)
    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
    }


def load_data():
    """Use the real Telco data if data/telco_churn.csv exists,
    otherwise fall back to the synthetic data.

    Returns (dataframe, source_name) where source_name is
    "real Telco data" or "synthetic data".
    """
    if os.path.exists(REAL_DATA_PATH):
        return load_real_data(), "real Telco data"
    return generate_data(), "synthetic data"


def compare_models():
    """Train Logistic Regression and Random Forest, compare them.

    Returns (results_dict, trained_models, x_test, y_test, source_name).
    """
    data, source = load_data()
    X = data[ALL_FEATURES]
    y = data["churn"]
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    models = {
        "LogisticRegression": build_pipeline(LogisticRegression(max_iter=1000)),
        "RandomForest": build_pipeline(
            RandomForestClassifier(n_estimators=100, random_state=42)
        ),
    }
    results = {}
    trained = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        results[name] = evaluate(model, x_test, y_test)
        trained[name] = model
    return results, trained, x_test, y_test, source


def predict_churn(model, customer):
    """Predict churn (0 = stay, 1 = leave) for one customer dict."""
    row = pd.DataFrame([customer])
    return int(model.predict(row)[0])
