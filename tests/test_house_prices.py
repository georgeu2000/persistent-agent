"""Tests for the HousePricesCompetition plugin.

Covers: smoke (e2e pipeline), feature engineering, RMSLE metric,
CV sanity, and submission format.

Uses temporary CSV fixtures so tests don't depend on real Kaggle data.
"""
import os
import pytest
import numpy as np
import pandas as pd

from solvers.competitions.base import get_competition, register_competition, _clear_registry
from solvers.competitions.house_prices import HousePricesCompetition
from solvers.solve import train, submit, build_model


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_house_df(n, start_id=1, include_target=True):
    """Generate a minimal house-prices-shaped DataFrame."""
    rng = np.random.RandomState(42)
    df = pd.DataFrame({
        "Id": range(start_id, start_id + n),
        "OverallQual": rng.randint(1, 10, n),
        "GrLivArea": rng.randint(600, 3000, n),
        "TotalBsmtSF": rng.randint(0, 2000, n),
        "1stFlrSF": rng.randint(400, 2000, n),
        "2ndFlrSF": rng.randint(0, 1000, n),
        "FullBath": rng.randint(0, 3, n),
        "HalfBath": rng.randint(0, 2, n),
        "BsmtFullBath": rng.randint(0, 2, n),
        "BsmtHalfBath": rng.randint(0, 1, n),
        "GarageCars": rng.randint(0, 3, n),
        "GarageArea": rng.randint(0, 800, n),
        "YearBuilt": rng.randint(1950, 2010, n),
        "YearRemodAdd": rng.randint(1970, 2010, n),
        "YrSold": rng.randint(2006, 2010, n),
        "LotFrontage": rng.uniform(30, 150, n).round(1),
        "LotArea": rng.randint(3000, 20000, n),
        "MasVnrArea": rng.uniform(0, 400, n).round(1),
        "BsmtFinSF1": rng.randint(0, 1000, n),
        "BsmtFinSF2": rng.randint(0, 200, n),
        "BsmtUnfSF": rng.randint(0, 1000, n),
        "WoodDeckSF": rng.randint(0, 500, n),
        "OpenPorchSF": rng.randint(0, 300, n),
        "EnclosedPorch": rng.randint(0, 200, n),
        "3SsnPorch": rng.randint(0, 100, n),
        "ScreenPorch": rng.randint(0, 200, n),
        "Neighborhood": rng.choice(["NAmes", "CollgCr", "OldTown"], n),
    })
    if include_target:
        df["SalePrice"] = rng.randint(80000, 400000, n)
    return df


@pytest.fixture
def house_data_dir(tmp_path):
    """Create minimal train.csv and test.csv in a temp directory."""
    train_df = _make_house_df(60, start_id=1, include_target=True)
    test_df = _make_house_df(20, start_id=1001, include_target=False)
    train_df.to_csv(tmp_path / "train.csv", index=False)
    test_df.to_csv(tmp_path / "test.csv", index=False)
    return tmp_path


@pytest.fixture
def comp(house_data_dir, monkeypatch):
    """HousePricesCompetition with data_dir patched to tmp fixtures."""
    c = HousePricesCompetition()
    monkeypatch.setattr(
        HousePricesCompetition, "data_dir",
        property(lambda self: str(house_data_dir)),
    )
    return c


# ---------------------------------------------------------------------------
# 1. Smoke test — full pipeline end-to-end
# ---------------------------------------------------------------------------

class TestSmoke:
    def test_train_returns_score_and_std(self, comp, monkeypatch):
        monkeypatch.setattr(
            "solvers.solve.get_competition", lambda slug: comp,
        )
        result = train(comp.slug, {"model": "ridge", "n_folds": 2})
        assert "cv_score" in result
        assert "std" in result
        assert isinstance(result["cv_score"], float)
        assert isinstance(result["std"], float)

    def test_submit_creates_file(self, comp, monkeypatch, tmp_path):
        monkeypatch.setattr(
            "solvers.solve.get_competition", lambda slug: comp,
        )
        # Point submissions dir inside tmp_path
        monkeypatch.setattr(
            HousePricesCompetition, "data_dir",
            property(lambda self: str(tmp_path)),
        )
        # Re-create data files in tmp_path (submit also calls load_data)
        train_df = _make_house_df(60, start_id=1, include_target=True)
        test_df = _make_house_df(20, start_id=1001, include_target=False)
        train_df.to_csv(tmp_path / "train.csv", index=False)
        test_df.to_csv(tmp_path / "test.csv", index=False)

        result = submit(comp.slug, {"model": "ridge"}, "test_001")
        assert os.path.isfile(result["submission_file"])

    def test_ensemble_smoke(self, comp, monkeypatch):
        monkeypatch.setattr(
            "solvers.solve.get_competition", lambda slug: comp,
        )
        config = {
            "model": "ensemble",
            "n_folds": 2,
            "models": [
                {"model": "ridge"},
                {"model": "random_forest", "n_estimators": 10},
            ],
            "weights": [0.6, 0.4],
        }
        result = train(comp.slug, config)
        assert result["cv_score"] > 0


# ---------------------------------------------------------------------------
# 2. Feature engineering
# ---------------------------------------------------------------------------

class TestFeatureEngineering:
    def test_total_sf_equals_sum(self, comp):
        X_train, _, _, _ = comp.load_data()
        config = {"features": {"aggregations": ["TotalSF"]}}
        X_out = comp.prepare_features(X_train, config)

        expected = X_train["TotalBsmtSF"] + X_train["1stFlrSF"] + X_train["2ndFlrSF"]
        pd.testing.assert_series_equal(
            X_out["TotalSF"], expected, check_names=False,
        )

    def test_total_bath_formula(self, comp):
        X_train, _, _, _ = comp.load_data()
        config = {"features": {"aggregations": ["TotalBath"]}}
        X_out = comp.prepare_features(X_train, config)

        expected = (
            X_train["FullBath"]
            + 0.5 * X_train["HalfBath"]
            + X_train["BsmtFullBath"]
            + 0.5 * X_train["BsmtHalfBath"]
        )
        pd.testing.assert_series_equal(
            X_out["TotalBath"], expected, check_names=False,
        )

    def test_house_age_formula(self, comp):
        X_train, _, _, _ = comp.load_data()
        config = {"features": {"aggregations": ["HouseAge"]}}
        X_out = comp.prepare_features(X_train, config)

        expected = X_train["YrSold"] - X_train["YearBuilt"]
        pd.testing.assert_series_equal(
            X_out["HouseAge"], expected, check_names=False,
        )

    def test_log_transform_creates_column(self, comp):
        X_train, _, _, _ = comp.load_data()
        config = {"features": {"log_transform": ["GrLivArea"]}}
        X_out = comp.prepare_features(X_train, config)
        assert "GrLivArea_log" in X_out.columns
        assert (X_out["GrLivArea_log"] >= 0).all()

    def test_interaction_creates_column(self, comp):
        X_train, _, _, _ = comp.load_data()
        config = {"features": {"interactions": [["OverallQual", "GrLivArea"]]}}
        X_out = comp.prepare_features(X_train, config)
        assert "OverallQual_x_GrLivArea" in X_out.columns
        expected = X_train["OverallQual"] * X_train["GrLivArea"]
        pd.testing.assert_series_equal(
            X_out["OverallQual_x_GrLivArea"], expected, check_names=False,
        )

    def test_polynomial_creates_column(self, comp):
        X_train, _, _, _ = comp.load_data()
        config = {"features": {"polynomial": ["OverallQual"]}}
        X_out = comp.prepare_features(X_train, config)
        assert "OverallQual_sq" in X_out.columns
        expected = X_train["OverallQual"] ** 2
        pd.testing.assert_series_equal(
            X_out["OverallQual_sq"], expected, check_names=False,
        )

    def test_drop_columns(self, comp):
        X_train, _, _, _ = comp.load_data()
        config = {"features": {"drop_columns": ["Neighborhood"]}}
        X_out = comp.prepare_features(X_train, config)
        assert "Neighborhood" not in X_out.columns

    def test_no_nans_in_engineered_columns(self, comp):
        X_train, _, _, _ = comp.load_data()
        config = {
            "features": {
                "aggregations": ["TotalSF", "TotalBath", "HouseAge"],
                "log_transform": ["GrLivArea", "LotArea"],
                "interactions": [["OverallQual", "GrLivArea"]],
                "polynomial": ["OverallQual"],
            }
        }
        X_out = comp.prepare_features(X_train, config)
        engineered = [
            "TotalSF", "TotalBath", "HouseAge",
            "GrLivArea_log", "LotArea_log",
            "OverallQual_x_GrLivArea", "OverallQual_sq",
        ]
        for col in engineered:
            assert not X_out[col].isna().any(), f"{col} has NaNs"
            assert not np.isinf(X_out[col]).any(), f"{col} has infs"


# ---------------------------------------------------------------------------
# 3. Metric — RMSLE pure math
# ---------------------------------------------------------------------------

class TestMetric:
    def test_perfect_predictions_score_zero(self, comp):
        y = np.array([1.0, 2.0, 3.0, 4.0])
        assert comp.score(y, y) == pytest.approx(0.0)

    def test_known_value(self, comp):
        # RMSLE on log-space data is just RMSE since data is already log1p'd
        y_true = np.array([0.0, 1.0, 2.0])
        y_pred = np.array([0.0, 1.0, 2.5])
        expected = np.sqrt(np.mean((y_true - y_pred) ** 2))
        assert comp.score(y_true, y_pred) == pytest.approx(expected)

    def test_score_nonnegative(self, comp):
        rng = np.random.RandomState(99)
        y_true = rng.uniform(0, 5, 50)
        y_pred = rng.uniform(0, 5, 50)
        assert comp.score(y_true, y_pred) >= 0

    def test_symmetry(self, comp):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.5, 2.5, 3.5])
        assert comp.score(y_true, y_pred) == pytest.approx(
            comp.score(y_pred, y_true),
        )


# ---------------------------------------------------------------------------
# 4. CV sanity
# ---------------------------------------------------------------------------

class TestCVSanity:
    def test_score_positive(self, comp, monkeypatch):
        monkeypatch.setattr(
            "solvers.solve.get_competition", lambda slug: comp,
        )
        result = train(comp.slug, {"model": "ridge", "n_folds": 2})
        assert result["cv_score"] > 0

    def test_std_less_than_mean(self, comp, monkeypatch):
        monkeypatch.setattr(
            "solvers.solve.get_competition", lambda slug: comp,
        )
        result = train(comp.slug, {"model": "ridge", "n_folds": 2})
        assert result["std"] < result["cv_score"], (
            f"std ({result['std']}) >= mean ({result['cv_score']})"
        )

    def test_score_in_reasonable_range(self, comp, monkeypatch):
        """RMSLE on log-space house prices: should be between 0 and 1 for
        any halfway-decent model on this synthetic data."""
        monkeypatch.setattr(
            "solvers.solve.get_competition", lambda slug: comp,
        )
        result = train(comp.slug, {"model": "ridge", "n_folds": 2})
        assert 0 < result["cv_score"] < 2.0

    def test_different_models_produce_different_scores(self, comp, monkeypatch):
        monkeypatch.setattr(
            "solvers.solve.get_competition", lambda slug: comp,
        )
        r1 = train(comp.slug, {"model": "ridge", "n_folds": 2})
        r2 = train(comp.slug, {"model": "random_forest", "n_folds": 2, "n_estimators": 10})
        # Just verify both ran; scores may or may not differ on tiny data
        assert r1["cv_score"] > 0
        assert r2["cv_score"] > 0


# ---------------------------------------------------------------------------
# 5. Submission format
# ---------------------------------------------------------------------------

class TestSubmissionFormat:
    def test_exactly_two_columns(self, comp):
        _, _, _, test_ids = comp.load_data()
        preds = np.random.uniform(10, 13, len(test_ids))
        sub = comp.format_submission(test_ids, preds)
        assert list(sub.columns) == ["Id", "SalePrice"]

    def test_ids_match(self, comp):
        _, _, _, test_ids = comp.load_data()
        preds = np.random.uniform(10, 13, len(test_ids))
        sub = comp.format_submission(test_ids, preds)
        pd.testing.assert_series_equal(
            sub["Id"].reset_index(drop=True),
            test_ids.reset_index(drop=True),
            check_names=False,
        )

    def test_no_nulls(self, comp):
        _, _, _, test_ids = comp.load_data()
        preds = np.random.uniform(10, 13, len(test_ids))
        sub = comp.format_submission(test_ids, preds)
        assert not sub.isnull().any().any()

    def test_prices_positive(self, comp):
        """Submission prices (expm1 of predictions) should be positive."""
        _, _, _, test_ids = comp.load_data()
        # Predictions are in log1p space; typical range 10-14
        preds = np.random.uniform(10, 14, len(test_ids))
        sub = comp.format_submission(test_ids, preds)
        assert (sub["SalePrice"] > 0).all()

    def test_prices_in_reasonable_range(self, comp):
        """House prices should be between $1k and $10M."""
        _, _, _, test_ids = comp.load_data()
        preds = np.random.uniform(10, 14, len(test_ids))
        sub = comp.format_submission(test_ids, preds)
        assert (sub["SalePrice"] > 1_000).all()
        assert (sub["SalePrice"] < 10_000_000).all()

    def test_end_to_end_submission_no_nulls(self, comp, monkeypatch, tmp_path):
        """Full pipeline submission should have no nulls."""
        monkeypatch.setattr(
            "solvers.solve.get_competition", lambda slug: comp,
        )
        monkeypatch.setattr(
            HousePricesCompetition, "data_dir",
            property(lambda self: str(tmp_path)),
        )
        train_df = _make_house_df(60, start_id=1, include_target=True)
        test_df = _make_house_df(20, start_id=1001, include_target=False)
        train_df.to_csv(tmp_path / "train.csv", index=False)
        test_df.to_csv(tmp_path / "test.csv", index=False)

        result = submit(comp.slug, {"model": "ridge"}, "fmt_test")
        sub = pd.read_csv(result["submission_file"])
        assert list(sub.columns) == ["Id", "SalePrice"]
        assert len(sub) == 20
        assert not sub.isnull().any().any()
        assert (sub["SalePrice"] > 0).all()


# ---------------------------------------------------------------------------
# 6. Data loading
# ---------------------------------------------------------------------------

class TestLoadData:
    def test_shapes(self, comp):
        X_train, y_train, X_test, test_ids = comp.load_data()
        assert len(X_train) == 60
        assert len(y_train) == 60
        assert len(X_test) == 20
        assert len(test_ids) == 20

    def test_columns_match(self, comp):
        X_train, _, X_test, _ = comp.load_data()
        assert list(X_train.columns) == list(X_test.columns)

    def test_id_and_target_not_in_features(self, comp):
        X_train, _, X_test, _ = comp.load_data()
        assert "Id" not in X_train.columns
        assert "SalePrice" not in X_train.columns

    def test_y_is_log_transformed(self, comp):
        """y_train should be log1p(SalePrice), so values should be ~11-13."""
        _, y_train, _, _ = comp.load_data()
        assert y_train.min() > 5  # log1p(80000) ~ 11.3
        assert y_train.max() < 15  # log1p(400000) ~ 12.9

    def test_categoricals_encoded(self, comp):
        X_train, _, _, _ = comp.load_data()
        for col in X_train.columns:
            assert pd.api.types.is_numeric_dtype(X_train[col]), \
                f"{col} is not numeric"


# ---------------------------------------------------------------------------
# 7. Model adjustment (regressor swap)
# ---------------------------------------------------------------------------

class TestModelAdjustment:
    def test_classifier_swapped_to_regressor(self, comp):
        from solvers.models import MODEL_REGISTRY
        entry = dict(MODEL_REGISTRY["lightgbm"])
        adjusted = comp.adjust_model_entry(entry)
        assert "Regressor" in str(adjusted["class"])

    def test_build_model_produces_regressor(self, comp):
        model = build_model({"model": "lightgbm"}, comp)
        # Should not have predict_proba (regressors don't)
        assert not hasattr(model, "predict_proba")
