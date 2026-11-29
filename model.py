from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def prepare(df):
    features = df[FEATURES].apply(pd.to_numeric, errors="raise").copy()
    features[ZERO_AS_MISSING] = features[ZERO_AS_MISSING].replace(0, float("nan"))
    return features


def train(dataset: Path):
    df = pd.read_csv(dataset)
    features = prepare(df)
    outcome = pd.to_numeric(df["Outcome"], errors="raise")
    if set(outcome.unique()) != {0, 1}:
        raise ValueError("Outcome must contain both 0 and 1 only.")

    x_train, x_test, y_train, y_test = train_test_split(
        features, outcome, test_size=0.2, stratify=outcome, random_state=2,
    )

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("forest", RandomForestClassifier(n_estimators=100, random_state=2)),
    ])
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    metrics = {
        "Training accuracy": accuracy_score(y_train, model.predict(x_train)),
        "Test accuracy": accuracy_score(y_test, predicted),
        "Precision": precision_score(y_test, predicted, zero_division=0),
        "Recall": recall_score(y_test, predicted, zero_division=0),
        "F1 score": f1_score(y_test, predicted, zero_division=0),
    }
    return model, metrics, confusion_matrix(y_test, predicted, labels=[0, 1])
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def prepare(df):
    features = df[FEATURES].apply(pd.to_numeric, errors="raise").copy()
    features[ZERO_AS_MISSING] = features[ZERO_AS_MISSING].replace(0, float("nan"))
    return features


def train(dataset: Path):
    df = pd.read_csv(dataset)
    features = prepare(df)
    outcome = pd.to_numeric(df["Outcome"], errors="raise")
    if set(outcome.unique()) != {0, 1}:
        raise ValueError("Outcome must contain both 0 and 1 only.")

    x_train, x_test, y_train, y_test = train_test_split(
        features, outcome, test_size=0.2, stratify=outcome, random_state=2,
    )

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("forest", RandomForestClassifier(n_estimators=100, random_state=2)),
    ])
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    metrics = {
        "Training accuracy": accuracy_score(y_train, model.predict(x_train)),
        "Test accuracy": accuracy_score(y_test, predicted),
        "Precision": precision_score(y_test, predicted, zero_division=0),
        "Recall": recall_score(y_test, predicted, zero_division=0),
        "F1 score": f1_score(y_test, predicted, zero_division=0),
    }
    return model, metrics, confusion_matrix(y_test, predicted, labels=[0, 1])
