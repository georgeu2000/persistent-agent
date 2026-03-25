from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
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
        """
        return {}

    def apply_feature_config(self, X, feature_config):
        """Apply feature engineering from config. Subclasses override for
        competition-specific aggregations."""
        if not feature_config:
            return X
        X = X.copy()
        new_cols = []

        # Aggregations (competition-specific, subclass populates via override)
        # Base handles only generic transforms

        # Log transforms
        for col in feature_config.get("log_transform", []):
            if col in X.columns and pd.api.types.is_numeric_dtype(X[col]):
                name = f"{col}_log"
                X[name] = np.log1p(X[col].clip(lower=0))
                new_cols.append(name)

        # Interactions
        for pair in feature_config.get("interactions", []):
            if (len(pair) == 2 and pair[0] in X.columns and pair[1] in X.columns
                    and pd.api.types.is_numeric_dtype(X[pair[0]])
                    and pd.api.types.is_numeric_dtype(X[pair[1]])):
                name = f"{pair[0]}_x_{pair[1]}"
                X[name] = X[pair[0]] * X[pair[1]]
                new_cols.append(name)

        # Polynomial (squared)
        for col in feature_config.get("polynomial", []):
            if col in X.columns and pd.api.types.is_numeric_dtype(X[col]):
                name = f"{col}_sq"
                X[name] = X[col] ** 2
                new_cols.append(name)

        # Drop columns
        drop = [c for c in feature_config.get("drop_columns", []) if c in X.columns]
        if drop:
            X = X.drop(columns=drop)

        # Clean only engineered columns (preserve original NaN semantics)
        for col in new_cols:
            if col in X.columns:
                X[col] = X[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)

        return X

    def prepare_features(self, X, config=None):
        """Apply feature engineering then strip metadata. Override if needed."""
        if config and "features" in config:
            X = self.apply_feature_config(X, config["features"])
        return X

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
