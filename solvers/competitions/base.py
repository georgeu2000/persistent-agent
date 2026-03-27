from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.model_selection import KFold


_REGISTRY = {}


class CompetitionBase(ABC):
    slug = None
    metric_name = None
    higher_is_better = None

    def __init__(self):
        missing = []
        for attr in ("slug", "metric_name", "higher_is_better"):
            if getattr(self, attr) is None:
                missing.append(attr)
        if missing:
            raise TypeError(
                f"{self.__class__.__name__} is missing required class attributes: "
                + ", ".join(missing)
            )

    @property
    def data_dir(self):
        return f"data/{self.slug}"

    @abstractmethod
    def load_data(self):
        """Return (X_train, y_train, X_test, test_ids).

        X_train, X_test: pd.DataFrame with matching columns.
        y_train: pd.Series.
        test_ids: pd.Series.
        """

    @abstractmethod
    def score(self, y_true, y_pred):
        """Evaluate predictions. Return a float."""

    @abstractmethod
    def format_submission(self, test_ids, predictions):
        """Build the submission DataFrame for Kaggle upload."""

    def predict(self, model, X):
        """Get predictions from a fitted model. Override for classification."""
        return model.predict(X)

    def adjust_model_entry(self, entry):
        """Adjust a MODEL_REGISTRY entry for this competition. Override to swap
        classifiers for regressors, change default params, etc."""
        return entry

    def feature_space(self):
        """Return structured feature engineering options for the proposer.

        Override to define what feature transforms are available. Keys:
          log_transformable: list of column names safe to log1p
          interactions: list of [col1, col2] pairs to multiply
          aggregations: dict of {name: expression} for computed features
          droppable: list of low-signal columns that can be dropped
          polynomial: list of columns safe to square
          target_encode: list of categorical columns for target encoding
          outlier_filter: list of example pandas query expressions
          row_filter: list of example pandas query expressions
        """
        return {}

    def apply_feature_config(self, X_train, X_test, feature_config, *,
                             y_train=None):
        """Apply feature engineering from config.

        X-only transforms (log, aggregations, interactions, polynomial, drop)
        are computed on combined train+test data for consistent distributions.
        Target encoding uses only train labels. Imputation is fitted on train,
        applied to both. Outlier/row filters apply to train only.

        Args:
            X_train: DataFrame of training features.
            X_test: DataFrame of test features (same columns as X_train).
            feature_config: dict of feature engineering options.
            y_train: target Series (required for target encoding).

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

        # --- Combine train+test for X-only transforms ---
        train_index = X_train.index
        test_index = X_test.index
        combined = pd.concat([X_train, X_test], axis=0, sort=False)
        n_train = len(X_train)
        new_cols = []

        # --- Aggregations via df.eval() ---
        agg_config = feature_config.get("aggregations")
        if agg_config:
            # Support both dict {"Name": "expr"} and list ["Name"] formats.
            # List format looks up expressions from feature_space().
            if isinstance(agg_config, list):
                space_aggs = self.feature_space().get("aggregations", {})
                agg_dict = {name: space_aggs[name] for name in agg_config
                            if name in space_aggs}
            else:
                agg_dict = agg_config
            for name, expr in agg_dict.items():
                try:
                    combined[name] = combined.eval(expr)
                    new_cols.append(name)
                except Exception:
                    pass  # skip expressions that fail

        # --- Log transforms ---
        for col in feature_config.get("log_transform", []):
            if col in combined.columns and pd.api.types.is_numeric_dtype(combined[col]):
                name = f"{col}_log"
                combined[name] = np.log1p(combined[col].clip(lower=0))
                new_cols.append(name)

        # --- Interactions ---
        for pair in feature_config.get("interactions", []):
            if (len(pair) == 2 and pair[0] in combined.columns
                    and pair[1] in combined.columns
                    and pd.api.types.is_numeric_dtype(combined[pair[0]])
                    and pd.api.types.is_numeric_dtype(combined[pair[1]])):
                name = f"{pair[0]}_x_{pair[1]}"
                combined[name] = combined[pair[0]] * combined[pair[1]]
                new_cols.append(name)

        # --- Polynomial (squared) ---
        for col in feature_config.get("polynomial", []):
            if col in combined.columns and pd.api.types.is_numeric_dtype(combined[col]):
                name = f"{col}_sq"
                combined[name] = combined[col] ** 2
                new_cols.append(name)

        # --- Drop columns ---
        drop = [c for c in feature_config.get("drop_columns", [])
                if c in combined.columns]
        if drop:
            combined = combined.drop(columns=drop)

        # --- Split back and restore indices ---
        X_train = combined.iloc[:n_train].copy()
        X_train.index = train_index
        X_test = combined.iloc[n_train:].copy()
        X_test.index = test_index

        # --- Target encoding (train labels only, train counts for smoothing) ---
        te_cols = feature_config.get("target_encode", [])
        te_smoothing = feature_config.get("te_smoothing", 20)
        if te_cols and y_train is not None:
            y_aligned = y_train.loc[X_train.index]
            global_mean = float(y_aligned.mean())

            for col in te_cols:
                if col not in X_train.columns:
                    continue
                cat_sum = y_aligned.groupby(X_train[col]).sum()
                cat_count_train = y_aligned.groupby(X_train[col]).count()
                cat_mean = cat_sum / cat_count_train

                te_name = f"{col}_te"

                # Train: smoothed LOO (leave-one-out)
                row_sum = X_train[col].map(cat_sum)
                row_count = X_train[col].map(cat_count_train)
                safe_denom = (row_count - 1).clip(lower=1)
                loo_mean = (row_sum - y_aligned) / safe_denom
                weight = (row_count - 1).clip(lower=0) / (
                    (row_count - 1).clip(lower=0) + te_smoothing)
                X_train[te_name] = weight * loo_mean + (1 - weight) * global_mean
                # Add regularization noise to prevent tree overfitting
                noise_std = float(y_aligned.std()) * 0.05
                rng = np.random.RandomState(42)
                X_train[te_name] += rng.normal(0, noise_std, len(X_train))
                new_cols.append(te_name)

                # Test: smoothed category mean using train counts only
                if len(X_test):
                    weight_test = cat_count_train / (cat_count_train
                                                     + te_smoothing)
                    smoothed = (weight_test * cat_mean
                                + (1 - weight_test) * global_mean)
                    X_test[te_name] = X_test[col].map(smoothed).fillna(
                        global_mean)

        # Clean only engineered columns (preserve original NaN semantics)
        for col in new_cols:
            if col in X_train.columns:
                X_train[col] = X_train[col].replace(
                    [np.inf, -np.inf], np.nan).fillna(0.0)
            if col in X_test.columns:
                X_test[col] = X_test[col].replace(
                    [np.inf, -np.inf], np.nan).fillna(0.0)

        return X_train, X_test

    def prepare_features(self, X_train, config=None, *, X_test=None,
                         y_train=None):
        """Apply feature engineering then strip metadata. Override if needed."""
        if X_test is None:
            X_test = X_train.iloc[:0].copy()
        if config and "features" in config:
            X_train, X_test = self.apply_feature_config(
                X_train, X_test, config["features"], y_train=y_train)
        return X_train, X_test

    def apply_post_process(self, preds, feature_config):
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

    def get_cv_groups(self, X):
        """Return group labels for GroupKFold, or None for ungrouped CV."""
        return None

    def get_cv_splitter(self, config):
        """Return a cross-validation splitter. Override for custom CV strategies."""
        n_folds = config.get("n_folds", 3)
        return KFold(n_splits=n_folds, shuffle=True, random_state=42)


def register_competition(cls):
    if not (isinstance(cls, type) and issubclass(cls, CompetitionBase)):
        raise TypeError(f"{cls} must be a subclass of CompetitionBase")
    slug = cls.slug
    if slug in _REGISTRY:
        raise ValueError(f"Competition '{slug}' already registered")
    _REGISTRY[slug] = cls


def get_competition(slug):
    if slug not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY)) or "(none)"
        raise KeyError(f"Unknown competition: {slug}. Available: {available}")
    return _REGISTRY[slug]()


def _clear_registry():
    """For tests only."""
    _REGISTRY.clear()
