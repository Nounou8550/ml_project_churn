"""Tests unitaires de model_pipeline.py."""

from sklearn.ensemble import RandomForestClassifier

from model_pipeline import evaluate_model, load_model, prepare_data, save_model, train_model


def test_prepare_data_shapes():
    x_train, x_test, y_train, y_test = prepare_data()
    assert x_train.shape[1] == 9
    assert len(x_train) == len(y_train) == 8000
    assert len(x_test) == len(y_test) == 2000


def test_train_returns_model():
    x_train, _, y_train, _ = prepare_data()
    model = train_model(x_train, y_train, n_estimators=10)
    assert isinstance(model, RandomForestClassifier)


def test_save_load_and_evaluate(tmp_path):
    x_train, x_test, y_train, y_test = prepare_data()
    model = train_model(x_train, y_train, n_estimators=10)
    path = tmp_path / "model.joblib"
    save_model(model, str(path))
    loaded = load_model(str(path))
    metrics = evaluate_model(loaded, x_test, y_test)
    assert 0.7 < metrics["accuracy"] <= 1.0
