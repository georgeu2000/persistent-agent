import sys
import json
import os
import importlib
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from solvers.models import MODEL_REGISTRY, SKIP_KEYS
from solvers.competitions.base import get_competition
import solvers.competitions.customer_churn  # noqa: F401 — register plugin

MAX_N_FOLDS = 3
MAX_ITERATIONS = 500
MAX_ENSEMBLE_MODELS = 3
_ITERATION_KEYS = {'n_estimators', 'iterations', 'max_iter'}


def validate_limits(config):
    """Check that n_folds and iteration params are within hard limits.

    Returns a list of error strings (empty if valid).
    """
    errors = []
    if 'n_folds' in config and config['n_folds'] > MAX_N_FOLDS:
        errors.append(f"n_folds={config['n_folds']} exceeds max {MAX_N_FOLDS}")
    for key in _ITERATION_KEYS:
        if key in config and config[key] > MAX_ITERATIONS:
            errors.append(f"{key}={config[key]} exceeds max {MAX_ITERATIONS}")
    if config.get('model') == 'ensemble':
        num_models = len(config.get('models', []))
        if num_models > MAX_ENSEMBLE_MODELS:
            errors.append(f"ensemble has {num_models} models, max is {MAX_ENSEMBLE_MODELS}")
        for i, sub in enumerate(config.get('models', [])):
            for err in validate_limits(sub):
                errors.append(f"models[{i}]: {err}")
    return errors


def _resolve_class(cls_or_str):
    if isinstance(cls_or_str, str):
        module_path, cls_name = cls_or_str.rsplit('.', 1)
        mod = importlib.import_module(module_path)
        return getattr(mod, cls_name)
    return cls_or_str


def build_model(config):
    model_name = config.get('model', 'lightgbm')
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model_name}'. Available: {', '.join(sorted(MODEL_REGISTRY))}")
    entry = MODEL_REGISTRY[model_name]
    cls = _resolve_class(entry['class'])

    params = dict(entry['default_params'])
    for k, v in config.items():
        if k not in SKIP_KEYS:
            params[k] = v

    # JSON lists -> tuples for params that expect tuples
    if 'hidden_layer_sizes' in params and isinstance(params['hidden_layer_sizes'], list):
        params['hidden_layer_sizes'] = tuple(params['hidden_layer_sizes'])

    estimator = cls(**params)

    if entry['needs_scaling']:
        model = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('model', estimator),
        ])
    else:
        model = estimator

    return model


def get_probabilities(model, X):
    if hasattr(model, 'predict_proba'):
        return model.predict_proba(X)[:, 1]
    elif hasattr(model, 'decision_function'):
        from scipy.special import expit
        return expit(model.decision_function(X))
    else:
        raise ValueError(f"Model {type(model).__name__} has no predict_proba or decision_function")


def validate_ensemble_config(config):
    if 'models' not in config or not isinstance(config['models'], list) or len(config['models']) == 0:
        raise ValueError("Ensemble config requires a non-empty 'models' list")
    for i, sc in enumerate(config['models']):
        if not isinstance(sc, dict) or 'model' not in sc:
            raise ValueError(f"Ensemble sub-config at index {i} must be a dict with a 'model' key")
    weights = config.get('weights')
    if weights is not None:
        if len(weights) != len(config['models']):
            raise ValueError(f"weights length ({len(weights)}) != models length ({len(config['models'])})")
        if any(w < 0 for w in weights):
            raise ValueError("All weights must be >= 0")
        if sum(weights) <= 0:
            raise ValueError("Weights must sum to > 0")


def normalize_weights(weights):
    total = sum(weights)
    return [w / total for w in weights]


def fit_ensemble(sub_configs, weights, X_train, y_train):
    models = [build_model(sc) for sc in sub_configs]
    for m in models:
        m.fit(X_train, y_train)
    return models, normalize_weights(weights)


def ensemble_predict(models, weights, X):
    preds = np.zeros(len(X))
    for model, w in zip(models, weights):
        preds += w * get_probabilities(model, X)
    return preds


def train(slug, config):
    comp = get_competition(slug)
    X, y, _, _ = comp.load_data()

    is_ensemble = config.get('model') == 'ensemble'
    if is_ensemble:
        validate_ensemble_config(config)
        sub_configs = config['models']
        raw_weights = config.get('weights', [1.0] * len(sub_configs))

    splitter = comp.get_cv_splitter(config)
    scores = []

    for train_idx, val_idx in splitter.split(X, y):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        if is_ensemble:
            models, weights = fit_ensemble(sub_configs, raw_weights, X_train, y_train)
            preds = ensemble_predict(models, weights, X_val)
        else:
            model = build_model(config)
            model.fit(X_train, y_train)
            preds = get_probabilities(model, X_val)

        scores.append(comp.score(y_val, preds))

    return {'cv_score': float(np.mean(scores)), 'std': float(np.std(scores))}


def submit(slug, config, experiment_id):
    comp = get_competition(slug)
    X_train, y_train, X_test, test_ids = comp.load_data()

    if config.get('model') == 'ensemble':
        validate_ensemble_config(config)
        sub_configs = config['models']
        raw_weights = config.get('weights', [1.0] * len(sub_configs))
        models, weights = fit_ensemble(sub_configs, raw_weights, X_train, y_train)
        preds = ensemble_predict(models, weights, X_test)
    else:
        model = build_model(config)
        model.fit(X_train, y_train)
        preds = get_probabilities(model, X_test)

    submission = comp.format_submission(test_ids, preds)
    submissions_dir = os.path.join(comp.data_dir, 'submissions')
    os.makedirs(submissions_dir, exist_ok=True)
    filename = os.path.join(submissions_dir, f"submission_{experiment_id}.csv")
    submission.to_csv(filename, index=False)

    return {'submission_file': filename}


if __name__ == '__main__':
    mode = sys.argv[1]

    if mode == 'validate':
        config = json.loads(sys.argv[2])
        errors = validate_limits(config)
        result = {'valid': len(errors) == 0, 'errors': errors}
    elif mode == 'train':
        slug = sys.argv[2]
        config = json.loads(sys.argv[3])
        result = train(slug, config)
    elif mode == 'submit':
        slug = sys.argv[2]
        config = json.loads(sys.argv[3])
        experiment_id = sys.argv[4]
        result = submit(slug, config, experiment_id)
    else:
        result = {'error': f'Unknown mode: {mode}'}

    print(json.dumps(result))
