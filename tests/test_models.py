import numpy as np
import pandas as pd
import pytest
from solvers.models import MODEL_REGISTRY
from solvers.solve import (
    build_model, ensemble_predict, normalize_weights,
    fit_ensemble, validate_ensemble_config, validate_limits,
    MAX_N_FOLDS, MAX_ITERATIONS, MAX_ENSEMBLE_MODELS,
)
from solvers.competitions.customer_churn import CustomerChurnCompetition

_churn = CustomerChurnCompetition()


def get_probabilities(model, X):
    return _churn.predict(model, X)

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
    preds = ensemble_predict(_churn, models, weights, X)

    assert preds.shape == (N_ROWS,)
    assert np.all(preds >= 0) and np.all(preds <= 1)


def test_ensemble_equal_weights(dummy_data):
    X, y = dummy_data
    sub_configs = [
        {"model": "logistic_regression"},
        {"model": "random_forest", "n_estimators": 50},
    ]
    models, weights = fit_ensemble(sub_configs, [1.0, 1.0], X, y)
    preds = ensemble_predict(_churn, models, weights, X)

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


@pytest.mark.parametrize("model_name", [
    name for name, entry in MODEL_REGISTRY.items()
    if not entry.get('handles_nan', False)
])
def test_models_handle_nan_input(model_name, dummy_data):
    """Models that don't natively handle NaN must still work because
    build_model wraps them with an imputer."""
    X, y = dummy_data
    X_nan = X.copy()
    # Sprinkle NaN into 10% of values
    rng = np.random.RandomState(99)
    mask = rng.random(X_nan.shape) < 0.1
    X_nan[mask] = np.nan

    model = build_model({"model": model_name})
    model.fit(X_nan, y)
    preds = model.predict(X_nan)
    assert len(preds) == len(y)
    assert not np.any(np.isnan(preds))


def test_validate_limits_rejects_n_folds():
    errors = validate_limits({"model": "lightgbm", "n_folds": 10})
    assert any("n_folds" in e for e in errors)


def test_validate_limits_rejects_n_estimators():
    errors = validate_limits({"model": "xgboost", "n_estimators": 1000})
    assert any("n_estimators" in e for e in errors)


def test_validate_limits_rejects_iterations():
    errors = validate_limits({"model": "catboost", "iterations": 999})
    assert any("iterations" in e for e in errors)


def test_validate_limits_rejects_max_iter():
    errors = validate_limits({"model": "logistic_regression", "max_iter": 2000})
    assert any("max_iter" in e for e in errors)


def test_validate_limits_accepts_within_bounds():
    errors = validate_limits({"model": "lightgbm", "n_estimators": 200, "n_folds": 3})
    assert errors == []


def test_validate_limits_rejects_ensemble_sub_models():
    config = {
        "model": "ensemble",
        "n_folds": 10,
        "models": [
            {"model": "lightgbm", "n_estimators": 1000},
            {"model": "catboost", "iterations": 800},
            {"model": "hist_gradient_boosting", "max_iter": 600},
        ],
    }
    errors = validate_limits(config)
    assert len(errors) == 4  # n_folds + 3 sub-models


def test_validate_limits_rejects_too_many_ensemble_models():
    config = {
        "model": "ensemble",
        "n_folds": 3,
        "models": [
            {"model": "xgboost", "n_estimators": 100},
            {"model": "lightgbm", "n_estimators": 100},
            {"model": "catboost", "iterations": 100},
            {"model": "xgboost", "n_estimators": 200},
        ],
    }
    errors = validate_limits(config)
    assert any("max is 3" in e for e in errors)
