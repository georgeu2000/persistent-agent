from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import OrdinalEncoder

from solvers.feature_engine import (
    apply_feature_config as _apply_fc,
    apply_post_process as _apply_pp,
)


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

    def predict_classification(self, model, X):
        """Get class-1 probabilities, with decision_function fallback."""
        if hasattr(model, "predict_proba"):
            return model.predict_proba(X)[:, 1]
        elif hasattr(model, "decision_function"):
            from scipy.special import expit
            return expit(model.decision_function(X))
        raise ValueError(f"{type(model).__name__} has no predict_proba or decision_function")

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

    def column_names(self):
        """Return training column names.

        Override this for competitions with expensive load_data() to avoid
        materializing the full dataset just for column introspection.
        Result is memoized after the first call.
        """
        if not hasattr(self, "_column_names"):
            X_train, _y, _X_test, _ids = self.load_data()
            self._column_names = X_train.columns.tolist()
        return self._column_names

    def full_feature_space(self):
        """Return feature_space enriched with available_columns from the data."""
        space = dict(self.feature_space())
        space.setdefault("available_columns", self.column_names())
        return space

    def apply_feature_config(self, X_train, X_test, feature_config, *,
                             y_train=None):
        """Apply feature engineering from config.

        Delegates to solvers.feature_engine.apply_feature_config.
        """
        return _apply_fc(X_train, X_test, feature_config, y_train=y_train,
                         feature_space_fn=self.feature_space)

    def encode_categoricals(self, X_train, X_test):
        """Detect and ordinal-encode categorical columns.

        Fit on X_train, transform both. NaN is filled with '__MISSING__'
        before encoding. Unknown categories in X_test get -1.
        """
        cat_cols = [c for c in X_train.columns
                    if not pd.api.types.is_numeric_dtype(X_train[c])]
        if not cat_cols:
            return X_train, X_test
        X_train = X_train.copy()
        X_test = X_test.copy()
        X_train[cat_cols] = X_train[cat_cols].fillna("__MISSING__")
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value",
                                 unknown_value=-1)
        X_train[cat_cols] = encoder.fit_transform(X_train[cat_cols])
        if len(X_test):
            X_test[cat_cols] = X_test[cat_cols].fillna("__MISSING__")
            X_test[cat_cols] = encoder.transform(X_test[cat_cols])
        return X_train, X_test

    def prepare_features(self, X_train, config=None, *, X_test=None,
                         y_train=None):
        """Apply feature engineering then encode categoricals. Override if needed."""
        if X_test is None:
            X_test = X_train.iloc[:0].copy()
        if config and "features" in config:
            X_train, X_test = self.apply_feature_config(
                X_train, X_test, config["features"], y_train=y_train)
        X_train, X_test = self.encode_categoricals(X_train, X_test)
        return X_train, X_test

    def apply_post_process(self, preds, feature_config):
        """Apply post-processing to predictions.

        Delegates to solvers.feature_engine.apply_post_process.
        """
        return _apply_pp(preds, feature_config)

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
