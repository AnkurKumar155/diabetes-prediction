import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def prepare(frame):
    features = frame[FEATURES].copy()
    features[ZERO_AS_MISSING] = features[ZERO_AS_MISSING].replace(0, float("nan"))
    return features


def train(dataset_path):
    data = pd.read_csv(dataset_path)
    x_train, x_test, y_train, y_test = train_test_split(
        prepare(data), data["Outcome"], test_size=0.2, stratify=data["Outcome"], random_state=2
    )
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), SVC(kernel="linear")
    )
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predicted, average="binary", zero_division=0
    )
    metrics = {
        "Training accuracy": model.score(x_train, y_train),
        "Test accuracy": accuracy_score(y_test, predicted),
        "Precision": precision,
        "Recall": recall,
        "F1 score": f1,
    }
    return model, metrics, confusion_matrix(y_test, predicted, labels=[0, 1])
