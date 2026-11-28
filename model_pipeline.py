"""Pipeline ML modulaire : prédiction du churn client (Churn_Modelling.csv)."""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"
COLUMNS_TO_DROP = ["RowNumber", "CustomerId", "Surname", "Geography"]
TARGET = "Exited"


def prepare_data(data_path=DATA_PATH, test_size=0.2, random_state=1):
    """Charge et prétraite les données.

    Étapes : lecture du CSV, encodage de Gender, suppression des colonnes
    inutiles, séparation features/cible, découpage train/test.

    Returns:
        tuple: x_train, x_test, y_train, y_test
    """
    df = pd.read_csv(data_path)
    df["Gender"] = LabelEncoder().fit_transform(df["Gender"])
    df = df.drop(columns=COLUMNS_TO_DROP)

    x = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(x, y, test_size=test_size, random_state=random_state)


def train_model(x_train, y_train, n_estimators=100, random_state=42):
    """Entraîne un RandomForestClassifier et retourne le modèle."""
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Évalue le modèle et retourne un dictionnaire de métriques."""
    y_pred = model.predict(x_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "report": classification_report(y_test, y_pred),
    }
    print(f"Accuracy : {metrics['accuracy'] * 100:.2f} %")
    print("Matrice de confusion :")
    print(metrics["confusion_matrix"])
    print(metrics["report"])
    return metrics


def save_model(model, path=MODEL_PATH):
    """Sauvegarde le modèle entraîné avec joblib."""
    joblib.dump(model, path)
    print(f"Modèle sauvegardé dans {path}")


def load_model(path=MODEL_PATH):
    """Charge un modèle sauvegardé avec joblib."""
    return joblib.load(path)
