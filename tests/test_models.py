import numpy as np
import pandas as pd
import pytest
from solvers.models import MODEL_REGISTRY
from solvers.solve import (
    build_model, get_probabilities, ensemble_predict, normalize_weights,
    fit_ensemble, validate_ensemble_config, enforce_limits,
    MAX_N_FOLDS, MAX_ITERATIONS,
)

N_ROWS = 200
N_FEATURES = 19


@pytest.fixture(scope="session")
def dummy_data():
    rng = np.random.RandomState(42)
    columns = [f"f{i}" for i in range(N_FEATURES)]
    X = pd.DataFrame(rng.randn(N_ROWS, N_FEATURES).astype(np.float32), columns=columns)
    y = rng.randint(0, 2, size=N_ROWS)
    return X, y


@pytest.mark.parametrize("model_name", sorted(MODEL_REGISTRY.keys()))
def test_model_sanity(model_name, dummy_data):
    X, y = dummy_data

    config = {"model": model_name}
    model = build_model(config)
    model.fit(X, y)
    probs = get_probabilities(model, X)

    assert probs.shape == (N_ROWS,), f"Expected shape ({N_ROWS},), got {probs.shape}"
    assert np.all(probs >= 0) and np.all(probs <= 1), (
        f"Probabilities out of [0,1]: min={probs.min()}, max={probs.max()}"
    )


def test_ensemble_sanity(dummy_data):
    X, y = dummy_data
    sub_configs = [
        {"model": "logistic_regression"},
        {"model": "random_forest", "n_estimators": 50},
    ]
    models, weights = fit_ensemble(sub_configs, [0.6, 0.4], X, y)
    preds = ensemble_predict(models, weights, X)

    assert preds.shape == (N_ROWS,)
    assert np.all(preds >= 0) and np.all(preds <= 1)


def test_ensemble_equal_weights(dummy_data):
    X, y = dummy_data
    sub_configs = [
        {"model": "logistic_regression"},
        {"model": "random_forest", "n_estimators": 50},
    ]
    models, weights = fit_ensemble(sub_configs, [1.0, 1.0], X, y)
    preds = ensemble_predict(models, weights, X)

    p0 = get_probabilities(models[0], X)
    p1 = get_probabilities(models[1], X)
    expected = (p0 + p1) / 2.0
    np.testing.assert_allclose(preds, expected, atol=1e-10)


def test_normalize_weights():
    assert normalize_weights([2, 3]) == [0.4, 0.6]
    assert normalize_weights([1, 1, 1]) == pytest.approx([1/3, 1/3, 1/3])


def test_validate_ensemble_missing_models():
    with pytest.raises(ValueError, match="non-empty 'models' list"):
        validate_ensemble_config({"model": "ensemble"})


def test_validate_ensemble_empty_models():
    with pytest.raises(ValueError, match="non-empty 'models' list"):
        validate_ensemble_config({"model": "ensemble", "models": []})


def test_validate_ensemble_sub_config_missing_model_key():
    with pytest.raises(ValueError, match="index 1 must be a dict with a 'model' key"):
        validate_ensemble_config({"model": "ensemble", "models": [
            {"model": "lightgbm"},
            {"n_estimators": 100},
        ]})


def test_validate_ensemble_weights_length_mismatch():
    with pytest.raises(ValueError, match="weights length"):
        validate_ensemble_config({"model": "ensemble", "models": [
            {"model": "lightgbm"},
            {"model": "xgboost"},
        ], "weights": [0.5]})


def test_validate_ensemble_negative_weights():
    with pytest.raises(ValueError, match="must be >= 0"):
        validate_ensemble_config({"model": "ensemble", "models": [
            {"model": "lightgbm"},
            {"model": "xgboost"},
        ], "weights": [-1.0, 2.0]})


def test_validate_ensemble_zero_sum_weights():
    with pytest.raises(ValueError, match="must sum to > 0"):
        validate_ensemble_config({"model": "ensemble", "models": [
            {"model": "lightgbm"},
            {"model": "xgboost"},
        ], "weights": [0.0, 0.0]})


def test_enforce_limits_caps_n_folds():
    config = {"model": "lightgbm", "n_folds": 10}
    enforce_limits(config)
    assert config["n_folds"] == MAX_N_FOLDS


def test_enforce_limits_caps_n_estimators():
    config = {"model": "xgboost", "n_estimators": 1000}
    enforce_limits(config)
    assert config["n_estimators"] == MAX_ITERATIONS


def test_enforce_limits_caps_iterations():
    config = {"model": "catboost", "iterations": 999}
    enforce_limits(config)
    assert config["iterations"] == MAX_ITERATIONS


def test_enforce_limits_caps_max_iter():
    config = {"model": "logistic_regression", "max_iter": 2000}
    enforce_limits(config)
    assert config["max_iter"] == MAX_ITERATIONS


def test_enforce_limits_no_change_within_bounds():
    config = {"model": "lightgbm", "n_estimators": 200, "n_folds": 3}
    enforce_limits(config)
    assert config["n_estimators"] == 200
    assert config["n_folds"] == 3


def test_enforce_limits_ensemble_sub_models():
    config = {
        "model": "ensemble",
        "n_folds": 10,
        "models": [
            {"model": "lightgbm", "n_estimators": 1000},
            {"model": "catboost", "iterations": 800},
            {"model": "hist_gradient_boosting", "max_iter": 600},
        ],
    }
    enforce_limits(config)
    assert config["n_folds"] == MAX_N_FOLDS
    assert config["models"][0]["n_estimators"] == MAX_ITERATIONS
    assert config["models"][1]["iterations"] == MAX_ITERATIONS
    assert config["models"][2]["max_iter"] == MAX_ITERATIONS


def test_enforce_limits_does_not_mutate_original():
    original = {"model": "lightgbm", "n_estimators": 1000, "n_folds": 10}
    import copy
    result = enforce_limits(copy.deepcopy(original))
    assert original["n_estimators"] == 1000
    assert original["n_folds"] == 10
    assert result["n_estimators"] == MAX_ITERATIONS
    assert result["n_folds"] == MAX_N_FOLDS
