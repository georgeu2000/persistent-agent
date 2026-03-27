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
from solvers.ensemble import (
    validate_ensemble_config, fit_ensemble, ensemble_predict,
    validate_stacking_config, stacking_train, stacking_submit,
    normalize_weights, _compute_base_oof, _base_col_names,
)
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
        scores = stacking_train(comp, config, X_raw, y, splitter, groups,
                                model_builder=build_model)
        return {'cv_score': float(np.mean(scores)), 'std': float(np.std(scores))}

    scores = []
    feature_config = config.get("features", {})
    split_args = (X_raw, y) if groups is None else (X_raw, y, groups)
    for train_idx, val_idx in splitter.split(*split_args):
        y_train_fold = y.iloc[train_idx]
        X_train, X_val = comp.prepare_features(
            X_raw.iloc[train_idx], config,
            X_test=X_raw.iloc[val_idx], y_train=y_train_fold)
        y_train = y_train_fold.loc[X_train.index]
        y_val = y.iloc[val_idx]

        if is_ensemble:
            models, weights = fit_ensemble(sub_configs, raw_weights, X_train,
                                           y_train, build_model, comp)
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
        preds = stacking_submit(comp, config, X_train_raw, y_train,
                                X_test_raw, splitter, groups,
                                model_builder=build_model)
    else:
        X_train, X_test = comp.prepare_features(
            X_train_raw, config, X_test=X_test_raw, y_train=y_train)
        y_train = y_train.loc[X_train.index]
        if config.get('model') == 'ensemble':
            validate_ensemble_config(config)
            sub_configs = config['models']
            raw_weights = config.get('weights', [1.0] * len(sub_configs))
            models, weights = fit_ensemble(sub_configs, raw_weights, X_train,
                                           y_train, build_model, comp)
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
        result = comp.full_feature_space()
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
