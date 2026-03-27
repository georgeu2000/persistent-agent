"""Feature engineering pipeline — pure functions with no competition coupling.

apply_feature_config: applies imputation, filters, aggregations, transforms,
    target encoding, and column cleanup.
apply_post_process: applies clip and expm1 post-processing to predictions.
"""
import hashlib
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer, KNNImputer

_TE_BASE_SEED = 42


def _apply_x_transforms(df, feature_config, feature_space_fn):
    """Compute pointwise X-only transforms and return (merged_df, new_col_names).

    Returns a defragmented DataFrame with new columns appended via pd.concat
    to avoid PerformanceWarning on already-fragmented frames.
    """
    pending = {}

    # --- Aggregations via df.eval() ---
    agg_config = feature_config.get("aggregations")
    if agg_config:
        if isinstance(agg_config, list):
            space_aggs = (feature_space_fn() if feature_space_fn else {}).get(
                "aggregations", {})
            agg_dict = {name: space_aggs[name] for name in agg_config
                        if name in space_aggs}
        else:
            agg_dict = agg_config
        for name, expr in agg_dict.items():
            try:
                pending[name] = df.eval(expr)
            except Exception as e:
                warnings.warn(
                    f"aggregation '{name}' failed: {e}")


    # --- Log transforms ---
    for col in feature_config.get("log_transform", []):
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            pending[f"{col}_log"] = np.log1p(df[col].clip(lower=0))

    # --- Interactions ---
    for pair in feature_config.get("interactions", []):
        if (len(pair) == 2 and pair[0] in df.columns
                and pair[1] in df.columns
                and pd.api.types.is_numeric_dtype(df[pair[0]])
                and pd.api.types.is_numeric_dtype(df[pair[1]])):
            pending[f"{pair[0]}_x_{pair[1]}"] = df[pair[0]] * df[pair[1]]

    # --- Polynomial (squared) ---
    for col in feature_config.get("polynomial", []):
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            pending[f"{col}_sq"] = df[col] ** 2

    # Merge via pd.concat to produce a defragmented frame
    if pending:
        new_df = pd.DataFrame(pending, index=df.index)
        merged = pd.concat([df, new_df], axis=1)
    else:
        merged = df

    return merged, list(pending.keys())


def _apply_target_encoding(X_train, X_test, te_cols, y_train, te_smoothing):
    """Apply smoothed leave-one-out target encoding.

    Train rows get LOO-smoothed values with regularization noise.
    Test rows get smoothed category means using train statistics only.

    Returns (X_train, X_test, new_col_names).
    """
    y_aligned = y_train.loc[X_train.index]
    global_mean = float(y_aligned.mean())
    te_train_pending = {}
    te_test_pending = {}
    new_cols = []
    noise_std = float(y_aligned.std()) * 0.05

    for col in te_cols:
        if col not in X_train.columns:
            warnings.warn(
                f"target_encode column '{col}' not found in training data, skipping")
            continue
        cat_sum = y_aligned.groupby(X_train[col]).sum()
        cat_count_train = y_aligned.groupby(X_train[col]).count()
        cat_mean = cat_sum / cat_count_train

        te_name = f"{col}_te"
        new_cols.append(te_name)

        # Train: smoothed LOO (leave-one-out)
        row_sum = X_train[col].map(cat_sum)
        row_count = X_train[col].map(cat_count_train)
        safe_denom = (row_count - 1).clip(lower=1)
        loo_mean = (row_sum - y_aligned) / safe_denom
        weight = (row_count - 1).clip(lower=0) / (
            (row_count - 1).clip(lower=0) + te_smoothing)
        te_values = weight * loo_mean + (1 - weight) * global_mean
        # Per-column deterministic seed for order-invariant, independent noise
        col_seed = int(hashlib.sha256(col.encode()).hexdigest(), 16) % (2**31)
        col_rng = np.random.RandomState(_TE_BASE_SEED ^ col_seed)
        te_values = te_values + col_rng.normal(0, noise_std, len(X_train))
        te_train_pending[te_name] = te_values

        # Test: smoothed category mean using train counts only
        if len(X_test):
            weight_test = cat_count_train / (cat_count_train
                                             + te_smoothing)
            smoothed = (weight_test * cat_mean
                        + (1 - weight_test) * global_mean)
            te_test_pending[te_name] = X_test[col].map(smoothed).fillna(
                global_mean)

    # Merge target-encoded columns via pd.concat to avoid fragmentation
    if te_train_pending:
        te_df = pd.DataFrame(te_train_pending, index=X_train.index)
        X_train = pd.concat([X_train, te_df], axis=1)
    if te_test_pending:
        te_df = pd.DataFrame(te_test_pending, index=X_test.index)
        X_test = pd.concat([X_test, te_df], axis=1)

    return X_train, X_test, new_cols


def apply_feature_config(X_train, X_test, feature_config, *,
                         y_train=None, feature_space_fn=None):
    """Apply feature engineering from config.

    When combine_train_test is True (via feature_config), X-only transforms
    (log, aggregations, interactions, polynomial, drop) are computed on
    combined train+test data for consistent distributions. When False
    (the default), transforms are applied to train and test independently.
    Target encoding always uses only train labels. Imputation is fitted on
    train, applied to both. Outlier/row filters apply to train only.

    Args:
        X_train: DataFrame of training features.
        X_test: DataFrame of test features (same columns as X_train).
        feature_config: dict of feature engineering options.
        y_train: target Series (required for target encoding).
        feature_space_fn: callable returning feature space dict (for
            list-format aggregation lookup).

    Returns:
        (X_train, X_test) tuple of transformed DataFrames.
    """
    if not feature_config:
        return X_train, X_test
    X_train = X_train.copy()
    X_test = X_test.copy()

    # --- Imputation: fit on train, apply to both ---
    strategy = feature_config.get("imputation")
    if strategy:
        numeric_cols = X_train.select_dtypes(include="number").columns.tolist()
        if numeric_cols:
            if strategy == "knn":
                imputer = KNNImputer(n_neighbors=5)
            elif strategy == "zero":
                imputer = SimpleImputer(strategy="constant", fill_value=0)
            else:
                imputer = SimpleImputer(strategy=strategy)
            X_train[numeric_cols] = imputer.fit_transform(X_train[numeric_cols])
            test_num_cols = [c for c in numeric_cols if c in X_test.columns]
            if test_num_cols and len(X_test):
                X_test[test_num_cols] = imputer.transform(X_test[test_num_cols])

    # --- Outlier filter (train only) ---
    outlier_expr = feature_config.get("outlier_filter")
    if outlier_expr:
        if y_train is not None:
            y_aligned = y_train.loc[X_train.index]
            X_train["_target"] = y_aligned.values
        try:
            X_train = X_train.query(outlier_expr)
        except Exception:
            pass  # silently skip bad expressions
        if "_target" in X_train.columns:
            X_train = X_train.drop(columns=["_target"])

    # --- Row filter (train only) ---
    row_expr = feature_config.get("row_filter")
    if row_expr:
        try:
            X_train = X_train.query(row_expr)
        except Exception:
            pass

    if len(X_train) == 0:
        filters = []
        if outlier_expr:
            filters.append(f"outlier_filter={outlier_expr!r}")
        if row_expr:
            filters.append(f"row_filter={row_expr!r}")
        raise ValueError(
            f"All training rows removed after filtering ({', '.join(filters)}). "
            "Loosen the filter expressions or check for column name mismatches.")

    # --- X-only transforms ---
    combine = feature_config.get("combine_train_test", False)
    new_cols = []

    if combine:
        # Combined path: concat, transform, split back
        train_index = X_train.index
        test_index = X_test.index
        combined = pd.concat([X_train, X_test], axis=0, sort=False)
        n_train = len(X_train)

        combined, new_cols = _apply_x_transforms(combined, feature_config,
                                                 feature_space_fn)

        drop = [c for c in feature_config.get("drop_columns", [])
                if c in combined.columns]
        if drop:
            combined = combined.drop(columns=drop)

        X_train = combined.iloc[:n_train].copy()
        X_train.index = train_index
        X_test = combined.iloc[n_train:].copy()
        X_test.index = test_index
    else:
        # Independent path: apply same pointwise transforms to each
        X_train, new_cols = _apply_x_transforms(X_train, feature_config,
                                                feature_space_fn)
        X_test, _ = _apply_x_transforms(X_test, feature_config,
                                        feature_space_fn)

        drop = [c for c in feature_config.get("drop_columns", [])
                if c in X_train.columns]
        if drop:
            X_train = X_train.drop(columns=drop)
        drop_test = [c for c in feature_config.get("drop_columns", [])
                     if c in X_test.columns]
        if drop_test:
            X_test = X_test.drop(columns=drop_test)

    # --- Target encoding (train labels only, train counts for smoothing) ---
    te_cols = feature_config.get("target_encode", [])
    te_smoothing = feature_config.get("te_smoothing", 20)
    if te_cols and y_train is not None:
        X_train, X_test, te_new = _apply_target_encoding(
            X_train, X_test, te_cols, y_train, te_smoothing)
        new_cols.extend(te_new)

    # Clean only engineered columns (preserve original NaN semantics)
    for col in new_cols:
        if col in X_train.columns:
            X_train[col] = X_train[col].replace(
                [np.inf, -np.inf], np.nan).fillna(0.0)
        if col in X_test.columns:
            X_test[col] = X_test[col].replace(
                [np.inf, -np.inf], np.nan).fillna(0.0)

    return X_train, X_test


def apply_post_process(preds, feature_config):
    """Apply post-processing to predictions."""
    pp = feature_config.get("post_process", {})
    if not pp:
        return preds
    if "clip" in pp:
        lo, hi = pp["clip"]
        preds = np.clip(preds, lo, hi)
    if "exp" in pp:
        preds = np.expm1(preds)
    return preds
