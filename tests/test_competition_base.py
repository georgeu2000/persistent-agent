"""Tests for the CompetitionBase contract and competition registry.

These tests define the interface that every competition plugin must satisfy.
They run against a minimal concrete subclass to verify the base class enforces
the contract, and against the registry to verify lookup behavior.
"""
import pytest
import numpy as np
import pandas as pd
from sklearn.model_selection import BaseCrossValidator

from solvers.competitions.base import CompetitionBase, get_competition, register_competition, _clear_registry


# ---------------------------------------------------------------------------
# Fixtures: a minimal valid implementation and a broken one
# ---------------------------------------------------------------------------

class ValidCompetition(CompetitionBase):
    slug = "test-valid"
    metric_name = "roc_auc"
    higher_is_better = True

    def load_data(self):
        n_train, n_test = 100, 20
        X_train = pd.DataFrame({"a": np.random.randn(n_train), "b": np.random.randn(n_train)})
        y_train = pd.Series(np.random.randint(0, 2, n_train))
        X_test = pd.DataFrame({"a": np.random.randn(n_test), "b": np.random.randn(n_test)})
        test_ids = pd.Series(range(n_test))
        return X_train, y_train, X_test, test_ids

    def score(self, y_true, y_pred):
        return float(np.mean((y_true - y_pred) ** 2))

    def format_submission(self, test_ids, predictions):
        return pd.DataFrame({"id": test_ids, "pred": predictions})


class ValidCompetitionWithFeatureSpace(ValidCompetition):
    slug = "test-valid-fs"

    def feature_space(self):
        return {
            "interactions": [["a", "b"]],
            "polynomial": ["a"],
        }


class CompetitionMissingSlug(CompetitionBase):
    metric_name = "brier_score"
    higher_is_better = False

    def load_data(self):
        return pd.DataFrame(), pd.Series(dtype=float), pd.DataFrame(), pd.Series(dtype=int)

    def score(self, y_true, y_pred):
        return 0.0

    def format_submission(self, test_ids, predictions):
        return pd.DataFrame()


class CompetitionMissingMetric(CompetitionBase):
    slug = "test-no-metric"
    higher_is_better = True

    def load_data(self):
        return pd.DataFrame(), pd.Series(dtype=float), pd.DataFrame(), pd.Series(dtype=int)

    def score(self, y_true, y_pred):
        return 0.0

    def format_submission(self, test_ids, predictions):
        return pd.DataFrame()


class CompetitionMissingHigherIsBetter(CompetitionBase):
    slug = "test-no-higher"
    metric_name = "mse"

    def load_data(self):
        return pd.DataFrame(), pd.Series(dtype=float), pd.DataFrame(), pd.Series(dtype=int)

    def score(self, y_true, y_pred):
        return 0.0

    def format_submission(self, test_ids, predictions):
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Contract: required class attributes
# ---------------------------------------------------------------------------

class TestRequiredClassAttributes:
    def test_missing_slug_raises(self):
        with pytest.raises(TypeError, match="slug"):
            CompetitionMissingSlug()

    def test_missing_metric_name_raises(self):
        with pytest.raises(TypeError, match="metric_name"):
            CompetitionMissingMetric()

    def test_missing_higher_is_better_raises(self):
        with pytest.raises(TypeError, match="higher_is_better"):
            CompetitionMissingHigherIsBetter()

    def test_valid_competition_instantiates(self):
        comp = ValidCompetition()
        assert comp.slug == "test-valid"
        assert comp.metric_name == "roc_auc"
        assert comp.higher_is_better is True


# ---------------------------------------------------------------------------
# Contract: required methods raise NotImplementedError on base class
# ---------------------------------------------------------------------------

class TestAbstractMethodsNotImplemented:
    """Attempting to instantiate CompetitionBase directly must fail because
    load_data, score, and format_submission are abstract."""

    def test_cannot_instantiate_base_directly(self):
        with pytest.raises(TypeError):
            CompetitionBase()


# ---------------------------------------------------------------------------
# Contract: load_data return types
# ---------------------------------------------------------------------------

class TestLoadData:
    def test_returns_four_values(self):
        comp = ValidCompetition()
        result = comp.load_data()
        assert len(result) == 4

    def test_X_train_is_dataframe(self):
        comp = ValidCompetition()
        X_train, _, _, _ = comp.load_data()
        assert isinstance(X_train, pd.DataFrame)

    def test_y_train_is_series(self):
        comp = ValidCompetition()
        _, y_train, _, _ = comp.load_data()
        assert isinstance(y_train, pd.Series)

    def test_X_test_is_dataframe(self):
        comp = ValidCompetition()
        _, _, X_test, _ = comp.load_data()
        assert isinstance(X_test, pd.DataFrame)

    def test_test_ids_is_series(self):
        comp = ValidCompetition()
        _, _, _, test_ids = comp.load_data()
        assert isinstance(test_ids, pd.Series)

    def test_X_train_and_y_train_same_length(self):
        comp = ValidCompetition()
        X_train, y_train, _, _ = comp.load_data()
        assert len(X_train) == len(y_train)

    def test_X_test_and_test_ids_same_length(self):
        comp = ValidCompetition()
        _, _, X_test, test_ids = comp.load_data()
        assert len(X_test) == len(test_ids)

    def test_X_train_and_X_test_same_columns(self):
        comp = ValidCompetition()
        X_train, _, X_test, _ = comp.load_data()
        assert list(X_train.columns) == list(X_test.columns)


# ---------------------------------------------------------------------------
# Contract: score() returns a float
# ---------------------------------------------------------------------------

class TestScore:
    def test_returns_float(self):
        comp = ValidCompetition()
        y_true = np.array([0, 1, 1, 0])
        y_pred = np.array([0.1, 0.9, 0.8, 0.2])
        result = comp.score(y_true, y_pred)
        assert isinstance(result, float)

    def test_perfect_predictions(self):
        comp = ValidCompetition()
        y_true = np.array([0, 1, 1, 0])
        y_pred = np.array([0.0, 1.0, 1.0, 0.0])
        result = comp.score(y_true, y_pred)
        assert isinstance(result, float)
        assert result == 0.0


# ---------------------------------------------------------------------------
# Contract: format_submission() returns a DataFrame
# ---------------------------------------------------------------------------

class TestFormatSubmission:
    def test_returns_dataframe(self):
        comp = ValidCompetition()
        test_ids = pd.Series([1, 2, 3])
        preds = np.array([0.1, 0.5, 0.9])
        result = comp.format_submission(test_ids, preds)
        assert isinstance(result, pd.DataFrame)

    def test_has_rows_matching_test_ids(self):
        comp = ValidCompetition()
        test_ids = pd.Series([1, 2, 3])
        preds = np.array([0.1, 0.5, 0.9])
        result = comp.format_submission(test_ids, preds)
        assert len(result) == len(test_ids)


# ---------------------------------------------------------------------------
# Contract: get_cv_splitter() has a default and returns a splitter
# ---------------------------------------------------------------------------

class TestGetCvSplitter:
    def test_default_returns_sklearn_splitter(self):
        comp = ValidCompetition()
        splitter = comp.get_cv_splitter({"n_folds": 3})
        assert isinstance(splitter, BaseCrossValidator)

    def test_default_respects_n_folds(self):
        comp = ValidCompetition()
        splitter = comp.get_cv_splitter({"n_folds": 2})
        assert splitter.get_n_splits() == 2

    def test_default_n_folds_is_3(self):
        comp = ValidCompetition()
        splitter = comp.get_cv_splitter({})
        assert splitter.get_n_splits() == 3


# ---------------------------------------------------------------------------
# Contract: data_dir property
# ---------------------------------------------------------------------------

class TestDataDir:
    def test_data_dir_derived_from_slug(self):
        comp = ValidCompetition()
        assert comp.data_dir == "data/test-valid"


# ---------------------------------------------------------------------------
# Registry: get_competition / register_competition
# ---------------------------------------------------------------------------

class TestRegistry:
    def setup_method(self):
        _clear_registry()

    def test_register_and_retrieve(self):
        register_competition(ValidCompetition)
        comp = get_competition("test-valid")
        assert isinstance(comp, ValidCompetition)

    def test_unknown_slug_raises_keyerror(self):
        with pytest.raises(KeyError, match="no-such-competition"):
            get_competition("no-such-competition")

    def test_register_duplicate_slug_raises(self):
        class AnotherValid(ValidCompetition):
            slug = "test-duplicate-check"

        register_competition(AnotherValid)
        with pytest.raises(ValueError, match="already registered"):
            register_competition(AnotherValid)

    def test_register_requires_competition_base_subclass(self):
        with pytest.raises(TypeError, match="must be a subclass"):
            register_competition(str)


# ---------------------------------------------------------------------------
# Contract: full_feature_space() merges available_columns from load_data
# ---------------------------------------------------------------------------

class TestFullFeatureSpace:
    def test_includes_available_columns(self):
        comp = ValidCompetition()
        result = comp.full_feature_space()
        assert "available_columns" in result
        assert result["available_columns"] == ["a", "b"]

    def test_preserves_existing_feature_space(self):
        comp = ValidCompetitionWithFeatureSpace()
        result = comp.full_feature_space()
        assert result["interactions"] == [["a", "b"]]
        assert result["polynomial"] == ["a"]
        assert result["available_columns"] == ["a", "b"]

    def test_empty_feature_space_still_has_columns(self):
        comp = ValidCompetition()
        assert comp.feature_space() == {}
        result = comp.full_feature_space()
        assert result["available_columns"] == ["a", "b"]

    def test_does_not_mutate_feature_space_dict(self):
        comp = ValidCompetitionWithFeatureSpace()
        original = comp.feature_space()
        comp.full_feature_space()
        assert "available_columns" not in original

    def test_column_names_default_uses_load_data(self):
        comp = ValidCompetition()
        assert comp.column_names() == ["a", "b"]

    def test_column_names_override_avoids_load_data(self):
        class CheapColumns(ValidCompetition):
            slug = "test-cheap"

            def column_names(self):
                return ["x", "y", "z"]

            def load_data(self):
                raise RuntimeError("should not be called")

        comp = CheapColumns()
        result = comp.full_feature_space()
        assert result["available_columns"] == ["x", "y", "z"]

    def test_preserves_curated_available_columns(self):
        class CuratedColumns(ValidCompetition):
            slug = "test-curated"

            def feature_space(self):
                return {"available_columns": ["curated_only"]}

        comp = CuratedColumns()
        result = comp.full_feature_space()
        assert result["available_columns"] == ["curated_only"]
