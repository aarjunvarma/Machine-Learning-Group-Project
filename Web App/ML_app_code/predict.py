"""Predictions from the model trained without diagnosis columns."""
from pathlib import Path

import joblib
import pandas as pd

MODEL = Path(__file__).with_name("model_without_diagnosis.joblib")


def load_model():
    return joblib.load(MODEL)


def predict(saved, data):
    """Return YES/NO for the "Mental Illness" question, one per row of raw survey data."""
    missing = [c for c in saved["columns"] if c not in data.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    # Values are passed as they are: the model was fitted on the raw strings, some lower case ("true"/"false").
    probability_no = saved["pipeline"].predict_proba(data[saved["columns"]])[:, 1]
    return pd.Series(["NO" if p > saved["threshold"] else "YES" for p in probability_no],
                     index=data.index, name="Prediction")
