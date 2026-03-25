from abc import ABC, abstractmethod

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

    def prepare_features(self, X):
        """Strip metadata columns before training/prediction. Override if needed."""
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
