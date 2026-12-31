"""Retrain without the columns that give the answer away.

Follow-up to the group project. Run from the repository root:
    python Scripts/train_without_diagnosis.py [path/to/survey.csv]

The label is the survey's own "Mental Illness" answer. Rows answering UNKNOWN are dropped.
The rare class (NO, under 3% of rows) is treated as the positive class in the scores.
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data" / "Patient_Characteristics_Survey__PCS___2019.csv"
MODEL = ROOT / "Web App" / "ML_app_code" / "model_without_diagnosis.joblib"

TARGET = "Mental Illness"
DIAGNOSIS = ["Serious Mental Illness", "Principal Diagnosis Class", "Additional Diagnosis Class"]
NOT_INPUTS = [TARGET, "Survey Year", "Three Digit Residence Zip Code"]
# Other conditions that mirror the "not mental illness" diagnosis classes.
OTHER_CONDITIONS = [
    "Intellectual Disability", "Autism Spectrum", "Other Developmental Disability", "Alcohol Related Disorder",
    "Drug Substance Disorder", "Opioid Related Disorder", "Alzheimer or Dementia", "Alcohol 12m Service",
    "Opioid 12m Service", "Drug/Substance 12m Service",
]


def build(model, columns):
    encode = ColumnTransformer([("onehot", OneHotEncoder(handle_unknown="ignore"), columns)])
    return make_pipeline(encode, model)


def candidates():
    for c in (0.1, 1.0):
        yield f"logistic regression C={c}", LogisticRegression(C=c, class_weight="balanced", max_iter=2000)
    for leaf in (20, 100):
        yield f"random forest min_samples_leaf={leaf}", RandomForestClassifier(
            n_estimators=150, min_samples_leaf=leaf, class_weight="balanced_subsample", random_state=42, n_jobs=-1
        )


def fit_best(columns, train, valid, y_train, y_valid):
    """Pick the model by validation ROC-AUC, then the threshold by validation balanced accuracy."""
    fitted = []
    for name, model in candidates():
        pipeline = build(model, columns).fit(train, y_train)
        probability = pipeline.predict_proba(valid)[:, 1]
        fitted.append((roc_auc_score(y_valid, probability), name, pipeline, probability))
    _, name, pipeline, probability = max(fitted, key=lambda item: item[0])
    threshold = max((i / 100 for i in range(1, 100)), key=lambda t: balanced_accuracy_score(y_valid, probability > t))
    return name, pipeline, threshold


def report(label, y, predicted, probability):
    tn, fp, fn, tp = confusion_matrix(y, predicted).ravel()
    print(f"{label:<38} auc={roc_auc_score(y, probability):.3f} balanced_acc={balanced_accuracy_score(y, predicted):.3f} "
          f"no_precision={precision_score(y, predicted, zero_division=0):.3f} no_recall={recall_score(y, predicted):.3f} "
          f"accuracy={(tn + tp) / len(y):.3f} tn={tn} fp={fp} fn={fn} tp={tp}")


def main():
    data = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else DATA, sep=";", dtype=str)
    known = data[data[TARGET].isin(["YES", "NO"])]
    y = (known[TARGET] == "NO").astype(int)
    print(f"rows {len(data)}, dropped unknown label {len(data) - len(known)}, NO share {y.mean():.3%}")

    train, rest, y_train, y_rest = train_test_split(known, y, test_size=0.4, stratify=y, random_state=42)
    valid, test, y_valid, y_test = train_test_split(rest, y_rest, test_size=0.5, stratify=y_rest, random_state=42)
    print(f"train {len(train)}, validation {len(valid)}, test {len(test)}")

    everything = [c for c in known.columns if c not in NOT_INPUTS]
    clean = [c for c in everything if c not in DIAGNOSIS]
    strict = [c for c in clean if c not in OTHER_CONDITIONS]

    dummy = DummyClassifier(strategy="most_frequent").fit(train, y_train)
    report("always YES", y_test, dummy.predict(test), dummy.predict_proba(test)[:, 1])

    for label, columns in [("with diagnosis columns", everything), ("without diagnosis columns", clean),
                           ("also without substance, developmental, dementia columns", strict)]:
        name, pipeline, threshold = fit_best(columns, train, valid, y_train, y_valid)
        probability = pipeline.predict_proba(test)[:, 1]
        report(label, y_test, probability > threshold, probability)
        print(f"    chosen: {name}, threshold {threshold}, inputs {len(columns)}")
        if columns is clean:
            joblib.dump({"pipeline": pipeline, "threshold": threshold, "columns": columns}, MODEL, compress=3)
            print(f"    saved {MODEL.name}: {MODEL.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
