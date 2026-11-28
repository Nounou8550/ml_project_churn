"""Pipeline Prefect : automatisation du projet de churn (Atelier 3)."""

import argparse
import subprocess
import sys

from prefect import flow, task

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

# Les étapes qualité/sécurité ne visent que ces 3 fichiers (rapide).
FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def run_cmd(cmd, check=True):
    """Exécute une commande avec l'interpréteur courant et affiche sa sortie."""
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    print(result.stdout)
    print(result.stderr)
    if check and result.returncode != 0:
        raise RuntimeError(f"Échec ({result.returncode}) : {' '.join(cmd)}")


# ---------- Tasks : suivi du code ----------
@task(name="Installer les dépendances")
def install_dependencies():
    run_cmd([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="Formatage du code (black)")
def format_code():
    run_cmd([sys.executable, "-m", "black", *FILES])


@task(name="Qualité du code (flake8)")
def check_quality():
    run_cmd([sys.executable, "-m", "flake8", "--max-line-length=100", *FILES])


@task(name="Sécurité du code (bandit)")
def check_security():
    run_cmd([sys.executable, "-m", "bandit", "-q", *FILES], check=False)


@task(name="Tests unitaires (pytest)")
def run_tests():
    run_cmd([sys.executable, "-m", "pytest", "-q", "test_model_pipeline.py"])


# ---------- Tasks : ML ----------
@task(name="Préparation des données")
def prepare_task():
    return prepare_data()


@task(name="Entraînement du modèle")
def train_task(x_train, y_train):
    return train_model(x_train, y_train)


@task(name="Sauvegarde du modèle")
def save_task(model):
    save_model(model)


@task(name="Chargement du modèle")
def load_task():
    return load_model()


@task(name="Évaluation du modèle")
def evaluate_task(model, x_test, y_test):
    return evaluate_model(model, x_test, y_test)


# ---------- Flows ----------
@flow(name="code")
def code_flow():
    """Installation + formatage + qualité + sécurité + tests."""
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_tests()


@flow(name="train")
def train_flow():
    """Préparation des données + entraînement (+ sauvegarde)."""
    x_train, x_test, y_train, y_test = prepare_task()
    model = train_task(x_train, y_train)
    save_task(model)
    return x_test, y_test


@flow(name="evaluate")
def evaluate_flow():
    """Chargement du modèle sauvegardé + évaluation."""
    _, x_test, _, y_test = prepare_task()
    model = load_task()
    evaluate_task(model, x_test, y_test)


@flow(name="all")
def all_flow():
    """Code -> préparation -> entraînement -> sauvegarde -> évaluation."""
    code_flow()
    x_train, x_test, y_train, y_test = prepare_task()
    model = train_task(x_train, y_train)
    save_task(model)
    evaluate_task(model, x_test, y_test)


FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "code": code_flow,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect - Churn")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    FLOWS[parser.parse_args().flow]()
