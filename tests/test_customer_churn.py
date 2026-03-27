"""Tests for the CustomerChurnCompetition plugin.

Uses temporary CSV fixtures so tests don't depend on real Kaggle data.
"""
import os
import pytest
import numpy as np
import pandas as pd

from solvers.competitions.base import get_competition, register_competition, _clear_registry
from solvers.competitions.customer_churn import CustomerChurnCompetition


@pytest.fixture
def churn_data_dir(tmp_path):
    """Create minimal train.csv and test.csv in a temp directory."""
    train = pd.DataFrame({
        "id": range(20),
        "gender": ["Male", "Female"] * 10,
        "SeniorCitizen": [0, 1] * 10,
        "tenure": np.random.randint(1, 72, 20),
        "MonthlyCharges": np.random.uniform(20, 100, 20).round(2),
        "TotalCharges": ["1000.5", "2000", "", "500.25", "3000"] * 4,
        "Churn": (["Yes"] * 5 + ["No"] * 5) * 2,
    })
    test = pd.DataFrame({
        "id": range(100, 105),
        "gender": ["Male", "Female", "Male", "Female", "Male"],
        "SeniorCitizen": [0, 1, 0, 1, 0],
        "tenure": [12, 24, 36, 48, 60],
        "MonthlyCharges": [50.0, 60.0, 70.0, 80.0, 90.0],
        "TotalCharges": ["600", "1440", "", "3840", "5400"],
        "Churn": ["No"] * 5,  # present in test but should be dropped
    })
    train.to_csv(tmp_path / "train.csv", index=False)
    test.to_csv(tmp_path / "test.csv", index=False)
    return tmp_path


@pytest.fixture
def comp(churn_data_dir, monkeypatch):
    """CustomerChurnCompetition with data_dir patched to tmp fixtures."""
    c = CustomerChurnCompetition()
    monkeypatch.setattr(
        CustomerChurnCompetition, "data_dir",
        property(lambda self: str(churn_data_dir)),
    )
    return c


class TestClassAttributes:
    def test_slug(self):
        assert CustomerChurnCompetition.slug == "playground-series-s6e3"

    def test_metric(self):
        assert CustomerChurnCompetition.metric_name == "roc_auc"

    def test_higher_is_better(self):
        assert CustomerChurnCompetition.higher_is_better is True


class TestLoadData:
    def test_returns_correct_shapes(self, comp):
        X_train, y_train, X_test, test_ids = comp.load_data()
        assert len(X_train) == 20
        assert len(y_train) == 20
        assert len(X_test) == 5
        assert len(test_ids) == 5

    def test_id_and_churn_not_in_features(self, comp):
        X_train, _, X_test, _ = comp.load_data()
        assert "id" not in X_train.columns
        assert "Churn" not in X_train.columns
        assert "id" not in X_test.columns
        assert "Churn" not in X_test.columns

    def test_columns_match(self, comp):
        X_train, _, X_test, _ = comp.load_data()
        assert list(X_train.columns) == list(X_test.columns)

    def test_y_train_is_binary(self, comp):
        _, y_train, _, _ = comp.load_data()
        assert set(y_train.unique()) == {0, 1}

    def test_total_charges_is_numeric(self, comp):
        X_train, _, X_test, _ = comp.load_data()
        assert pd.api.types.is_numeric_dtype(X_train["TotalCharges"])
        assert pd.api.types.is_numeric_dtype(X_test["TotalCharges"])

    def test_empty_total_charges_filled_with_zero(self, comp):
        X_train, _, X_test, _ = comp.load_data()
        assert not X_train["TotalCharges"].isna().any()
        assert not X_test["TotalCharges"].isna().any()

    def test_categoricals_present_in_raw_data(self, comp):
        """load_data returns raw data; categoricals are encoded in prepare_features."""
        X_train, _, _, _ = comp.load_data()
        cat_cols = [c for c in X_train.columns
                    if not pd.api.types.is_numeric_dtype(X_train[c])]
        assert len(cat_cols) > 0, "Expected raw categorical columns from load_data"

    def test_categoricals_encoded_after_prepare(self, comp):
        X_train, y, X_test, _ = comp.load_data()
        X_train, X_test = comp.prepare_features(X_train, {}, X_test=X_test,
                                                 y_train=y)
        for col in X_train.columns:
            assert pd.api.types.is_numeric_dtype(X_train[col]), \
                f"Column {col} is not numeric after prepare_features"

    def test_test_ids_preserved(self, comp):
        _, _, _, test_ids = comp.load_data()
        assert list(test_ids) == list(range(100, 105))


class TestScore:
    def test_perfect_score(self, comp):
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0.0, 0.0, 1.0, 1.0])
        assert comp.score(y_true, y_pred) == 1.0

    def test_worst_score(self, comp):
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([1.0, 1.0, 0.0, 0.0])
        assert comp.score(y_true, y_pred) == 0.0

    def test_returns_float(self, comp):
        y_true = np.array([0, 1, 1, 0])
        y_pred = np.array([0.3, 0.7, 0.6, 0.4])
        assert isinstance(comp.score(y_true, y_pred), float)


class TestFormatSubmission:
    def test_columns(self, comp):
        test_ids = pd.Series([1, 2, 3])
        preds = np.array([0.1, 0.5, 0.9])
        result = comp.format_submission(test_ids, preds)
        assert list(result.columns) == ["id", "Churn"]

    def test_length(self, comp):
        test_ids = pd.Series([1, 2, 3])
        preds = np.array([0.1, 0.5, 0.9])
        result = comp.format_submission(test_ids, preds)
        assert len(result) == 3


class TestRegistry:
    def test_registered_with_correct_slug(self):
        _clear_registry()
        register_competition(CustomerChurnCompetition)
        comp = get_competition("playground-series-s6e3")
        assert isinstance(comp, CustomerChurnCompetition)
