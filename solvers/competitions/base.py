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

    def apply_feature_config(self, X, feature_config, *, y=None,
                             is_train=False, fitted_state=None):
        """Apply feature engineering from config.

        Args:
            X: DataFrame of features.
            feature_config: dict of feature engineering options.
            y: target Series (required for target encoding on train).
            is_train: True when processing training data.
            fitted_state: dict of fitted encoders/imputers from a prior
                          is_train=True call. Required for stateful transforms
                          on val/test data.

        Returns:
            (X, fitted_state) tuple.
        """
        if not feature_config:
            return X, fitted_state or {}
        X = X.copy()
        state = dict(fitted_state) if fitted_state else {}
        new_cols = []

        # --- Imputation (before other transforms) ---
        strategy = feature_config.get("imputation")
        if strategy:
            numeric_cols = X.select_dtypes(include="number").columns.tolist()
            if numeric_cols:
                if is_train:
                    if strategy == "knn":
                        imputer = KNNImputer(n_neighbors=5)
                    elif strategy == "zero":
                        imputer = SimpleImputer(strategy="constant", fill_value=0)
                    else:
                        imputer = SimpleImputer(strategy=strategy)
                    X[numeric_cols] = imputer.fit_transform(X[numeric_cols])
                    state["imputer"] = imputer
                    state["imputer_cols"] = numeric_cols
                else:
                    imputer = state.get("imputer")
                    imp_cols = state.get("imputer_cols", numeric_cols)
                    if imputer is not None:
                        X[imp_cols] = imputer.transform(X[imp_cols])

        # --- Outlier filter (train only) ---
        outlier_expr = feature_config.get("outlier_filter")
        if outlier_expr and is_train:
            if y is not None:
                X["_target"] = y.values
            try:
                X = X.query(outlier_expr)
            except Exception:
                pass  # silently skip bad expressions
            if "_target" in X.columns:
                X = X.drop(columns=["_target"])

        # --- Row filter (train only) ---
        row_expr = feature_config.get("row_filter")
        if row_expr and is_train:
            try:
                X = X.query(row_expr)
            except Exception:
                pass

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
                    X[name] = X.eval(expr)
                    new_cols.append(name)
                except Exception:
                    pass  # skip expressions that fail

        # --- Target encoding (smoothed LOO on train, smoothed mean on val/test) ---
        te_cols = feature_config.get("target_encode", [])
        te_smoothing = feature_config.get("te_smoothing", 20)
        if te_cols:
            if is_train and y is not None:
                y_aligned = y.loc[X.index]
                global_mean = float(y_aligned.mean())
                te_state = {"global_mean": global_mean, "smoothing": te_smoothing}
                for col in te_cols:
                    if col not in X.columns:
                        continue
                    cat_sum = y_aligned.groupby(X[col]).sum()
                    cat_count = y_aligned.groupby(X[col]).count()
                    te_state[col] = {
                        "cat_sum": cat_sum,
                        "cat_count": cat_count,
                    }
                    # Smoothed LOO: blend LOO estimate toward global mean
                    row_sum = X[col].map(cat_sum)
                    row_count = X[col].map(cat_count)
                    # LOO numerator/denominator
                    loo_mean = (row_sum - y_aligned) / (row_count - 1)
                    # Smooth: weight by (count-1) vs smoothing param
                    weight = (row_count - 1) / (row_count - 1 + te_smoothing)
                    te_name = f"{col}_te"
                    X[te_name] = weight * loo_mean + (1 - weight) * global_mean
                    X[te_name] = X[te_name].fillna(global_mean)
                    # Add regularization noise to prevent tree overfitting
                    noise_std = float(y_aligned.std()) * 0.05
                    rng = np.random.RandomState(42)
                    X[te_name] += rng.normal(0, noise_std, len(X))
                    new_cols.append(te_name)
                state["target_encoders"] = te_state
            else:
                te_state = state.get("target_encoders", {})
                global_mean = te_state.get("global_mean", 0)
                smoothing = te_state.get("smoothing", 20)
                for col in te_cols:
                    if col not in X.columns or col not in te_state:
                        continue
                    cat_sum = te_state[col]["cat_sum"]
                    cat_count = te_state[col]["cat_count"]
                    cat_mean = cat_sum / cat_count
                    # Smooth: blend category mean toward global mean
                    weight = cat_count / (cat_count + smoothing)
                    smoothed = weight * cat_mean + (1 - weight) * global_mean
                    te_name = f"{col}_te"
                    X[te_name] = X[col].map(smoothed).fillna(global_mean)
                    new_cols.append(te_name)

        # --- Log transforms ---
        for col in feature_config.get("log_transform", []):
            if col in X.columns and pd.api.types.is_numeric_dtype(X[col]):
                name = f"{col}_log"
                X[name] = np.log1p(X[col].clip(lower=0))
                new_cols.append(name)

        # --- Interactions ---
        for pair in feature_config.get("interactions", []):
            if (len(pair) == 2 and pair[0] in X.columns and pair[1] in X.columns
                    and pd.api.types.is_numeric_dtype(X[pair[0]])
                    and pd.api.types.is_numeric_dtype(X[pair[1]])):
                name = f"{pair[0]}_x_{pair[1]}"
                X[name] = X[pair[0]] * X[pair[1]]
                new_cols.append(name)

        # --- Polynomial (squared) ---
        for col in feature_config.get("polynomial", []):
            if col in X.columns and pd.api.types.is_numeric_dtype(X[col]):
                name = f"{col}_sq"
                X[name] = X[col] ** 2
                new_cols.append(name)

        # --- Drop columns ---
        drop = [c for c in feature_config.get("drop_columns", []) if c in X.columns]
        if drop:
            X = X.drop(columns=drop)

        # Clean only engineered columns (preserve original NaN semantics)
        for col in new_cols:
            if col in X.columns:
                X[col] = X[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)

        return X, state

    def prepare_features(self, X, config=None, *, y=None, is_train=False,
                         fitted_state=None):
        """Apply feature engineering then strip metadata. Override if needed."""
        state = fitted_state or {}
        if config and "features" in config:
            X, state = self.apply_feature_config(
                X, config["features"], y=y, is_train=is_train,
                fitted_state=fitted_state)
        return X, state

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
