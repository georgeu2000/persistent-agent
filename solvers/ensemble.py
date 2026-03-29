"""Ensemble and stacking model logic.

All functions accept a `model_builder` callable (typically solve.build_model)
to avoid circular imports with solve.py.
"""
import numpy as np
import pandas as pd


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


def fit_ensemble(sub_configs, weights, X_train, y_train, model_builder,
                 comp=None):
    models = [model_builder(sc, comp) for sc in sub_configs]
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


def _compute_base_oof(comp, base_configs, config, X_raw, y, splitter, groups,
                      model_builder):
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
        X_train, X_val = comp.prepare_features(
            X_raw.iloc[train_idx], config,
            X_test=X_raw.iloc[val_idx], y_train=y_train_fold)
        y_train = y_train_fold.loc[X_train.index]

        for j, bc in enumerate(base_configs):
            model = model_builder(bc, comp)
            model.fit(X_train, y_train)
            oof_preds[val_idx, j] = comp.predict(model, X_val)

    return oof_preds


def stacking_train(comp, config, X_raw, y, splitter, groups,
                   model_builder):
    """Train stacking and return per-fold CV scores (no meta-learner leakage).

    The base-model OOF matrix is split again by the same folds: the
    meta-learner trains on training-fold OOF rows and is scored on
    held-out-fold OOF rows, giving an honest nested estimate.
    """
    base_configs = config['base_models']
    meta_config = config.get('meta_model', {'model': 'ridge'})

    oof_preds = _compute_base_oof(comp, base_configs, config, X_raw, y,
                                  splitter, groups,
                                  model_builder=model_builder)
    col_names = _base_col_names(len(base_configs))

    # Calculate correlation matrix of OOF predictions
    meta_X_full = pd.DataFrame(oof_preds, columns=col_names)
    corr_matrix = meta_X_full.corr().round(3).to_string()

    # Second pass: cross-validate the meta-learner on the OOF matrix
    scores = []
    meta_oof_predictions = np.zeros(len(y))
    meta_oof_actuals = np.zeros(len(y))
    split_args = (X_raw, y) if groups is None else (X_raw, y, groups)
    for train_idx, val_idx in splitter.split(*split_args):
        meta_X_train = pd.DataFrame(oof_preds[train_idx], columns=col_names)
        meta_X_val = pd.DataFrame(oof_preds[val_idx], columns=col_names)
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        meta_model = model_builder(meta_config, comp)
        meta_model.fit(meta_X_train, y_train)
        preds = comp.predict(meta_model, meta_X_val)
        meta_oof_predictions[val_idx] = preds
        meta_oof_actuals[val_idx] = y_val.values
        scores.append(comp.score(y_val, preds))

    return scores, corr_matrix, meta_oof_predictions, meta_oof_actuals


def stacking_submit(comp, config, X_train_raw, y_train, X_test_raw, splitter,
                    groups, model_builder):
    """Train base models on full training set, predict test, then meta-predict."""
    base_configs = config['base_models']
    meta_config = config.get('meta_model', {'model': 'ridge'})
    n_base = len(base_configs)
    col_names = _base_col_names(n_base)

    # OOF predictions for meta-learner training (shared helper)
    oof_preds = _compute_base_oof(comp, base_configs, config, X_train_raw,
                                  y_train, splitter, groups,
                                  model_builder=model_builder)

    # Train meta-learner on full OOF
    meta_X = pd.DataFrame(oof_preds, columns=col_names)
    meta_model = model_builder(meta_config, comp)
    meta_model.fit(meta_X, y_train)

    # Train base models on full training set, predict test
    X_train, X_test = comp.prepare_features(
        X_train_raw, config, X_test=X_test_raw, y_train=y_train)
    y_train = y_train.loc[X_train.index]
    test_base_preds = np.zeros((len(X_test), n_base))
    for j, bc in enumerate(base_configs):
        model = model_builder(bc, comp)
        model.fit(X_train, y_train)
        test_base_preds[:, j] = comp.predict(model, X_test)

    test_meta_X = pd.DataFrame(test_base_preds, columns=col_names)
    return comp.predict(meta_model, test_meta_X)
