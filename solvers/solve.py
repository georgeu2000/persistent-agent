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
import solvers.competitions  # noqa: F401 — auto-discover plugins

MAX_N_FOLDS = 5
MAX_ITERATIONS = 1000
MAX_ENSEMBLE_MODELS = 3
_ITERATION_KEYS = {'n_estimators', 'iterations', 'max_iter'}


def validate_limits(config):
    """Check that n_folds and iteration params are within hard limits.

    Returns a list of error strings (empty if valid).
    """
    errors = []
    if 'n_folds' in config:
        if config['n_folds'] < 2:
            errors.append(f"n_folds={config['n_folds']} must be at least 2")
        if config['n_folds'] > MAX_N_FOLDS:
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
    if config.get('model') == 'stacking':
        try:
            validate_stacking_config(config)
        except ValueError as e:
            errors.append(str(e))
            return errors
        num_base = len(config['base_models'])
        if num_base > MAX_ENSEMBLE_MODELS:
            errors.append(f"stacking has {num_base} base models, max is {MAX_ENSEMBLE_MODELS}")
        for i, sub in enumerate(config['base_models']):
            for err in validate_limits(sub):
                errors.append(f"base_models[{i}]: {err}")
        for err in validate_limits(config['meta_model']):
            errors.append(f"meta_model: {err}")
    return errors


def _resolve_class(cls_or_str):
    if isinstance(cls_or_str, str):
        module_path, cls_name = cls_or_str.rsplit('.', 1)
        mod = importlib.import_module(module_path)
        return getattr(mod, cls_name)
    return cls_or_str


def build_model(config, comp=None):
    model_name = config.get('model', 'lightgbm')
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model_name}'. Available: {', '.join(sorted(MODEL_REGISTRY))}")
    entry = dict(MODEL_REGISTRY[model_name])
    if comp is not None:
        entry = comp.adjust_model_entry(entry)
    cls = _resolve_class(entry['class'])

    params = dict(entry['default_params'])
    strip_keys = entry.get('strip_config_keys', set())
    for k, v in config.items():
        if k not in SKIP_KEYS and k not in strip_keys:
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
    elif not entry.get('handles_nan', False):
        model = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('model', estimator),
        ])
    else:
        model = estimator

    return model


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


def fit_ensemble(sub_configs, weights, X_train, y_train, comp=None):
    models = [build_model(sc, comp) for sc in sub_configs]
    for m in models:
        m.fit(X_train, y_train)
    return models, normalize_weights(weights)


def ensemble_predict(comp, models, weights, X):
    preds = np.zeros(len(X))
    for model, w in zip(models, weights):
        preds += w * comp.predict(model, X)
    return preds


def validate_stacking_config(config):
    if 'base_models' not in config or not isinstance(config['base_models'], list) or len(config['base_models']) == 0:
        raise ValueError("Stacking config requires a non-empty 'base_models' list")
    for i, sc in enumerate(config['base_models']):
        if not isinstance(sc, dict) or 'model' not in sc:
            raise ValueError(f"Stacking base_models[{i}] must be a dict with a 'model' key")
    meta = config.get('meta_model')
    if not isinstance(meta, dict) or 'model' not in meta:
        raise ValueError("Stacking config requires a 'meta_model' dict with a 'model' key")


def _base_col_names(n_base):
    return [f"base_{j}" for j in range(n_base)]


def _compute_base_oof(comp, base_configs, config, X_raw, y, splitter, groups):
    """Generate out-of-fold predictions for each base model.

    Returns an (n_samples, n_base) array where each row's predictions come
    from a model that never trained on that row.
    """
    n_samples = len(y)
    n_base = len(base_configs)
    oof_preds = np.zeros((n_samples, n_base))
    split_args = (X_raw, y) if groups is None else (X_raw, y, groups)

    for train_idx, val_idx in splitter.split(*split_args):
        y_train_fold = y.iloc[train_idx]
        X_train, state = comp.prepare_features(
            X_raw.iloc[train_idx], config, y=y_train_fold, is_train=True)
        y_train = y_train_fold.loc[X_train.index]
        X_val, _ = comp.prepare_features(
            X_raw.iloc[val_idx], config, is_train=False, fitted_state=state)

        for j, bc in enumerate(base_configs):
            model = build_model(bc, comp)
            model.fit(X_train, y_train)
            oof_preds[val_idx, j] = comp.predict(model, X_val)

    return oof_preds


def stacking_train(comp, config, X_raw, y, splitter, groups):
    """Train stacking and return per-fold CV scores (no meta-learner leakage).

    The base-model OOF matrix is split again by the same folds: the
    meta-learner trains on training-fold OOF rows and is scored on
    held-out-fold OOF rows, giving an honest nested estimate.
    """
    base_configs = config['base_models']
    meta_config = config.get('meta_model', {'model': 'ridge'})

    oof_preds = _compute_base_oof(comp, base_configs, config, X_raw, y, splitter, groups)
    col_names = _base_col_names(len(base_configs))

    # Second pass: cross-validate the meta-learner on the OOF matrix
    scores = []
    split_args = (X_raw, y) if groups is None else (X_raw, y, groups)
    for train_idx, val_idx in splitter.split(*split_args):
        meta_X_train = pd.DataFrame(oof_preds[train_idx], columns=col_names)
        meta_X_val = pd.DataFrame(oof_preds[val_idx], columns=col_names)
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        meta_model = build_model(meta_config, comp)
        meta_model.fit(meta_X_train, y_train)
        preds = comp.predict(meta_model, meta_X_val)
        scores.append(comp.score(y_val, preds))

    return scores


def stacking_submit(comp, config, X_train_raw, y_train, X_test_raw, splitter, groups):
    """Train base models on full training set, predict test, then meta-predict."""
    base_configs = config['base_models']
    meta_config = config.get('meta_model', {'model': 'ridge'})
    n_base = len(base_configs)
    col_names = _base_col_names(n_base)

    # OOF predictions for meta-learner training (shared helper)
    oof_preds = _compute_base_oof(comp, base_configs, config, X_train_raw, y_train, splitter, groups)

    # Train meta-learner on full OOF
    meta_X = pd.DataFrame(oof_preds, columns=col_names)
    meta_model = build_model(meta_config, comp)
    meta_model.fit(meta_X, y_train)

    # Train base models on full training set, predict test
    X_train, state = comp.prepare_features(
        X_train_raw, config, y=y_train, is_train=True)
    y_train = y_train.loc[X_train.index]
    X_test, _ = comp.prepare_features(
        X_test_raw, config, is_train=False, fitted_state=state)
    test_base_preds = np.zeros((len(X_test), n_base))
    for j, bc in enumerate(base_configs):
        model = build_model(bc, comp)
        model.fit(X_train, y_train)
        test_base_preds[:, j] = comp.predict(model, X_test)

    test_meta_X = pd.DataFrame(test_base_preds, columns=col_names)
    return comp.predict(meta_model, test_meta_X)


def train(slug, config):
    comp = get_competition(slug)
    X_raw, y, _, _ = comp.load_data()

    model_type = config.get('model', 'lightgbm')
    is_ensemble = model_type == 'ensemble'
    is_stacking = model_type == 'stacking'

    if is_ensemble:
        validate_ensemble_config(config)
        sub_configs = config['models']
        raw_weights = config.get('weights', [1.0] * len(sub_configs))
    if is_stacking:
        validate_stacking_config(config)

    splitter = comp.get_cv_splitter(config)
    groups = comp.get_cv_groups(X_raw)

    if is_stacking:
        scores = stacking_train(comp, config, X_raw, y, splitter, groups)
        return {'cv_score': float(np.mean(scores)), 'std': float(np.std(scores))}

    scores = []
    feature_config = config.get("features", {})
    split_args = (X_raw, y) if groups is None else (X_raw, y, groups)
    for train_idx, val_idx in splitter.split(*split_args):
        y_train_fold = y.iloc[train_idx]
        X_train, state = comp.prepare_features(
            X_raw.iloc[train_idx], config, y=y_train_fold, is_train=True)
        y_train = y_train_fold.loc[X_train.index]
        X_val, _ = comp.prepare_features(
            X_raw.iloc[val_idx], config, is_train=False, fitted_state=state)
        y_val = y.iloc[val_idx]

        if is_ensemble:
            models, weights = fit_ensemble(sub_configs, raw_weights, X_train, y_train, comp)
            preds = ensemble_predict(comp, models, weights, X_val)
        else:
            model = build_model(config, comp)
            model.fit(X_train, y_train)
            preds = comp.predict(model, X_val)

        preds = comp.apply_post_process(preds, feature_config)
        scores.append(comp.score(y_val, preds))

    return {'cv_score': float(np.mean(scores)), 'std': float(np.std(scores))}


def submit(slug, config, experiment_id):
    comp = get_competition(slug)
    X_train_raw, y_train, X_test_raw, test_ids = comp.load_data()

    feature_config = config.get("features", {})
    if config.get('model') == 'stacking':
        validate_stacking_config(config)
        splitter = comp.get_cv_splitter(config)
        groups = comp.get_cv_groups(X_train_raw)
        preds = stacking_submit(comp, config, X_train_raw, y_train, X_test_raw, splitter, groups)
    else:
        X_train, state = comp.prepare_features(
            X_train_raw, config, y=y_train, is_train=True)
        y_train = y_train.loc[X_train.index]
        X_test, _ = comp.prepare_features(
            X_test_raw, config, is_train=False, fitted_state=state)
        if config.get('model') == 'ensemble':
            validate_ensemble_config(config)
            sub_configs = config['models']
            raw_weights = config.get('weights', [1.0] * len(sub_configs))
            models, weights = fit_ensemble(sub_configs, raw_weights, X_train, y_train, comp)
            preds = ensemble_predict(comp, models, weights, X_test)
        else:
            model = build_model(config, comp)
            model.fit(X_train, y_train)
            preds = comp.predict(model, X_test)

    preds = comp.apply_post_process(preds, feature_config)
    submission = comp.format_submission(test_ids, preds)
    submissions_dir = os.path.join(comp.data_dir, 'submissions')
    os.makedirs(submissions_dir, exist_ok=True)
    filename = os.path.join(submissions_dir, f"submission_{experiment_id}.csv")
    submission.to_csv(filename, index=False)

    return {'submission_file': filename}


if __name__ == '__main__':
    mode = sys.argv[1]

    if mode == 'limits':
        result = {
            'max_n_folds': MAX_N_FOLDS,
            'max_iterations': MAX_ITERATIONS,
            'max_ensemble_models': MAX_ENSEMBLE_MODELS,
        }
    elif mode == 'feature_space':
        slug = sys.argv[2]
        comp = get_competition(slug)
        result = comp.feature_space()
    elif mode == 'competition_meta':
        slug = sys.argv[2]
        comp = get_competition(slug)
        result = {
            'metric_name': comp.metric_name,
            'higher_is_better': comp.higher_is_better,
        }
    elif mode == 'validate':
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
