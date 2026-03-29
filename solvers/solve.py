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


def extract_feature_importances(model, feature_names):
    estimator = model.named_steps['model'] if hasattr(model, 'named_steps') else model
    if hasattr(estimator, 'feature_importances_'):
        importances = estimator.feature_importances_
        return dict(zip(feature_names, importances))
    elif hasattr(estimator, 'coef_'):
        importances = np.abs(estimator.coef_)
        if importances.ndim > 1:
            importances = importances[0]
        return dict(zip(feature_names, importances))
    return {}


def format_feature_importances(importances_dict):
    if not importances_dict:
        return "Not available for this model type."
    
    total = sum(importances_dict.values())
    if total > 0:
        importances_dict = {k: v / total for k, v in importances_dict.items()}
        
    sorted_imp = sorted(importances_dict.items(), key=lambda x: x[1], reverse=True)
    top_10 = ", ".join([f"{k}" for k, v in sorted_imp[:10]])
    bottom_10 = ", ".join([f"{k}" for k, v in sorted_imp[-10:]])
    return f"Top: {top_10} | Bottom: {bottom_10}"


WORST_N = 20
TOP_FEATURES_N = 10


def compute_error_analysis(oof_predictions, oof_actuals, X_prepared, importances_raw):
    """Compute feature-level error patterns for the worst-predicted rows.

    Returns a dict with worst_rows (list of dicts) and population_stats (dict of feature stats).
    """
    if not importances_raw or len(oof_predictions) < WORST_N:
        return {}

    residuals = np.array(oof_actuals) - np.array(oof_predictions)
    abs_residuals = np.abs(residuals)
    worst_indices = np.argsort(abs_residuals)[-WORST_N:][::-1]

    # Top features by importance
    sorted_features = sorted(importances_raw.items(), key=lambda x: -x[1])
    top_feature_names = [f for f, _ in sorted_features[:TOP_FEATURES_N]]
    # Only use features that exist in X_prepared
    top_feature_names = [f for f in top_feature_names if f in X_prepared.columns]

    if not top_feature_names:
        return {}

    # Worst rows: feature values + actual + predicted
    worst_rows = []
    for idx in worst_indices:
        row = {
            'actual': float(oof_actuals[idx]),
            'predicted': float(oof_predictions[idx]),
            'residual': float(residuals[idx]),
        }
        for feat in top_feature_names:
            val = X_prepared.iloc[idx][feat]
            row[feat] = None if pd.isna(val) else val
            # Convert numpy types to native Python
            if isinstance(row[feat], (np.integer,)):
                row[feat] = int(row[feat])
            elif isinstance(row[feat], (np.floating,)):
                row[feat] = float(row[feat])
        worst_rows.append(row)

    # Population stats for each top feature
    population_stats = {}
    for feat in top_feature_names:
        col = X_prepared[feat]
        if pd.api.types.is_numeric_dtype(col):
            population_stats[feat] = {
                'type': 'numeric',
                'mean': float(col.mean()),
                'median': float(col.median()),
                'std': float(col.std()) if len(col) > 1 else 0.0,
            }
        else:
            vc = col.value_counts()
            population_stats[feat] = {
                'type': 'categorical',
                'top_category': str(vc.index[0]) if len(vc) > 0 else None,
                'top_frequency': float(vc.iloc[0] / len(col)) if len(vc) > 0 else 0.0,
                'n_categories': int(vc.shape[0]),
            }

    return {
        'worst_rows': worst_rows,
        'population_stats': population_stats,
        'top_features': top_feature_names,
    }


def train(slug, config):
    comp = get_competition(slug)
    X_raw, y, _, _ = comp.load_data()

    feature_dictionary = ", ".join([f"{col}: {dtype}" for col, dtype in X_raw.dtypes.items()])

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
        scores, corr_matrix, oof_preds, oof_acts = stacking_train(
            comp, config, X_raw, y, splitter, groups,
            model_builder=build_model)
        result = {
            'cv_score': float(np.mean(scores)),
            'std': float(np.std(scores)),
            'model_correlation_matrix': corr_matrix,
            'feature_dictionary': feature_dictionary,
            'oof_predictions': oof_preds.tolist(),
            'oof_actuals': oof_acts.tolist(),
        }

        # Calculate average feature importance across base models
        X_train_full, _ = comp.prepare_features(X_raw, config, y_train=y)
        feature_names = X_train_full.columns.tolist()
        importances_list = []
        for bc in config.get('base_models', []):
            m = build_model(bc, comp)
            m.fit(X_train_full, y.loc[X_train_full.index])
            imp = extract_feature_importances(m, feature_names)
            if imp:
                importances_list.append(imp)

        if importances_list:
            avg_imp = {f: float(np.mean([i.get(f, 0.0) for i in importances_list])) for f in feature_names}
            result['feature_importance'] = format_feature_importances(avg_imp)
            result['feature_importances_raw'] = avg_imp

            try:
                error_data = compute_error_analysis(
                    oof_preds, oof_acts, X_train_full, avg_imp)
                if error_data:
                    result['error_analysis'] = error_data
            except Exception:
                pass

        return result

    scores = []
    feature_config = config.get("features", {})
    split_args = (X_raw, y) if groups is None else (X_raw, y, groups)
    
    last_models = None
    last_model = None
    last_features = None

    oof_predictions = np.zeros(len(y))
    oof_actuals = np.zeros(len(y))

    oof_base_preds = None
    if is_ensemble:
        oof_base_preds = {i: np.zeros(len(y)) for i in range(len(sub_configs))}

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
            for i, m in enumerate(models):
                oof_base_preds[i][val_idx] = comp.predict(m, X_val)
            preds = ensemble_predict(comp, models, weights, X_val)
            last_models = models
            last_features = X_train.columns.tolist()
        else:
            model = build_model(config, comp)
            model.fit(X_train, y_train)
            preds = comp.predict(model, X_val)
            last_model = model
            last_features = X_train.columns.tolist()

        preds = comp.apply_post_process(preds, feature_config)
        oof_predictions[val_idx] = preds
        oof_actuals[val_idx] = y_val.values
        scores.append(comp.score(y_val, preds))

    result = {
        'cv_score': float(np.mean(scores)),
        'std': float(np.std(scores)),
        'feature_dictionary': feature_dictionary,
        'oof_predictions': oof_predictions.tolist(),
        'oof_actuals': oof_actuals.tolist(),
    }

    if is_ensemble:
        df_oof = pd.DataFrame({f"base_{i}": oof_base_preds[i] for i in range(len(sub_configs))})
        result['model_correlation_matrix'] = df_oof.corr().round(3).to_string()

    if is_ensemble and last_models and last_features:
        importances_list = []
        for m in last_models:
            imp = extract_feature_importances(m, last_features)
            if imp:
                importances_list.append(imp)
        if importances_list:
            avg_imp = {f: float(np.mean([i.get(f, 0.0) for i in importances_list])) for f in last_features}
            result['feature_importance'] = format_feature_importances(avg_imp)
            result['feature_importances_raw'] = avg_imp
    elif last_model and last_features:
        importances = extract_feature_importances(last_model, last_features)
        if importances:
            result['feature_importance'] = format_feature_importances(importances)
            result['feature_importances_raw'] = {k: float(v) for k, v in importances.items()}

    # Error analysis: compute feature-level patterns for worst predictions
    importances_raw = result.get('feature_importances_raw')
    if importances_raw:
        try:
            X_full, _ = comp.prepare_features(X_raw, config, y_train=y)
            error_data = compute_error_analysis(
                oof_predictions, oof_actuals, X_full, importances_raw)
            if error_data:
                result['error_analysis'] = error_data
        except Exception:
            pass  # Non-critical — don't break training on analysis failure

    return result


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
