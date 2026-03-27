"""Characterization tests for train() and submit() orchestration.

Uses a minimal in-memory competition to test the orchestration logic
independent of any specific competition plugin or real data.
"""
import os
import pytest
import numpy as np
import pandas as pd

from solvers.competitions.base import CompetitionBase, register_competition, _clear_registry
from solvers.solve import train, submit


# ---------------------------------------------------------------------------
# Minimal competition that works entirely in memory
# ---------------------------------------------------------------------------

class InMemoryCompetition(CompetitionBase):
    slug = "test-solve-inmem"
    metric_name = "accuracy"
    higher_is_better = True

    _n_train = 200
    _n_test = 20

    def load_data(self):
        rng = np.random.RandomState(42)
        n = self._n_train + self._n_test
        X = pd.DataFrame({
            f"f{i}": rng.randn(n).astype(np.float32) for i in range(5)
        })
        # Binary target with signal from f0
        y_all = (X["f0"] + X["f1"] + rng.normal(0, 0.5, n) > 0).astype(int)

        X_train = X.iloc[:self._n_train].reset_index(drop=True)
        y_train = pd.Series(y_all.iloc[:self._n_train].values)
        X_test = X.iloc[self._n_train:].reset_index(drop=True)
        test_ids = pd.Series(range(1000, 1000 + self._n_test))
        return X_train, y_train, X_test, test_ids

    def predict(self, model, X):
        if hasattr(model, "predict_proba"):
            return model.predict_proba(X)[:, 1]
        return model.predict(X)

    def score(self, y_true, y_pred):
        return float(np.mean((y_true - (y_pred > 0.5).astype(int)) == 0))

    def format_submission(self, test_ids, predictions):
        return pd.DataFrame({"id": test_ids, "pred": predictions})


@pytest.fixture(autouse=True)
def register_comp():
    _clear_registry()
    register_competition(InMemoryCompetition)
    yield
    _clear_registry()


SLUG = InMemoryCompetition.slug


# ---------------------------------------------------------------------------
# train() tests
# ---------------------------------------------------------------------------

class TestTrain:
    def test_returns_cv_score_and_std(self):
        result = train(SLUG, {"model": "lightgbm", "n_folds": 2})
        assert "cv_score" in result
        assert "std" in result
        assert isinstance(result["cv_score"], float)
        assert isinstance(result["std"], float)

    def test_score_is_finite(self):
        result = train(SLUG, {"model": "lightgbm", "n_folds": 2})
        assert np.isfinite(result["cv_score"])
        assert np.isfinite(result["std"])

    def test_different_models_produce_different_scores(self):
        r1 = train(SLUG, {"model": "lightgbm", "n_folds": 2})
        r2 = train(SLUG, {"model": "random_forest", "n_folds": 2, "n_estimators": 20})
        # Scores should differ (not identical)
        assert r1["cv_score"] != r2["cv_score"]

    def test_ensemble_returns_score(self):
        config = {
            "model": "ensemble",
            "n_folds": 2,
            "models": [
                {"model": "lightgbm"},
                {"model": "random_forest", "n_estimators": 10},
            ],
            "weights": [0.6, 0.4],
        }
        result = train(SLUG, config)
        assert "cv_score" in result
        assert np.isfinite(result["cv_score"])

    def test_stacking_returns_score(self):
        config = {
            "model": "stacking",
            "n_folds": 2,
            "base_models": [
                {"model": "lightgbm"},
                {"model": "random_forest", "n_estimators": 10},
            ],
            "meta_model": {"model": "lightgbm"},
        }
        result = train(SLUG, config)
        assert "cv_score" in result
        assert np.isfinite(result["cv_score"])

    def test_feature_config_applied(self):
        config_plain = {"model": "lightgbm", "n_folds": 2}
        config_feats = {
            "model": "lightgbm", "n_folds": 2,
            "features": {"log_transform": ["f0"], "polynomial": ["f1"]},
        }
        r1 = train(SLUG, config_plain)
        r2 = train(SLUG, config_feats)
        # Scores should differ since features change the input
        assert r1["cv_score"] != r2["cv_score"]

    def test_post_process_applied(self, tmp_path, monkeypatch):
        """Verify post-processing affects submission predictions."""
        monkeypatch.setattr(InMemoryCompetition, "data_dir",
                            property(lambda self: str(tmp_path)))
        config = {
            "model": "lightgbm",
            "features": {"post_process": {"clip": [0.3, 0.7]}},
        }
        result = submit(SLUG, config, "test_pp")
        df = pd.read_csv(result["submission_file"])
        assert df["pred"].min() >= 0.3 - 1e-9
        assert df["pred"].max() <= 0.7 + 1e-9


# ---------------------------------------------------------------------------
# submit() tests
# ---------------------------------------------------------------------------

class TestSubmit:
    def test_creates_submission_csv(self, tmp_path, monkeypatch):
        monkeypatch.setattr(InMemoryCompetition, "data_dir",
                            property(lambda self: str(tmp_path)))
        result = submit(SLUG, {"model": "lightgbm"}, "test_001")
        assert "submission_file" in result
        assert os.path.isfile(result["submission_file"])

    def test_submission_has_correct_rows(self, tmp_path, monkeypatch):
        monkeypatch.setattr(InMemoryCompetition, "data_dir",
                            property(lambda self: str(tmp_path)))
        result = submit(SLUG, {"model": "lightgbm"}, "test_002")
        df = pd.read_csv(result["submission_file"])
        assert len(df) == InMemoryCompetition._n_test

    def test_submission_no_nulls(self, tmp_path, monkeypatch):
        monkeypatch.setattr(InMemoryCompetition, "data_dir",
                            property(lambda self: str(tmp_path)))
        result = submit(SLUG, {"model": "lightgbm"}, "test_003")
        df = pd.read_csv(result["submission_file"])
        assert not df.isna().any().any()

    def test_ensemble_submission(self, tmp_path, monkeypatch):
        monkeypatch.setattr(InMemoryCompetition, "data_dir",
                            property(lambda self: str(tmp_path)))
        config = {
            "model": "ensemble",
            "models": [
                {"model": "lightgbm"},
                {"model": "random_forest", "n_estimators": 10},
            ],
            "weights": [0.5, 0.5],
        }
        result = submit(SLUG, config, "test_ens")
        assert os.path.isfile(result["submission_file"])

    def test_stacking_submission(self, tmp_path, monkeypatch):
        monkeypatch.setattr(InMemoryCompetition, "data_dir",
                            property(lambda self: str(tmp_path)))
        config = {
            "model": "stacking",
            "n_folds": 2,
            "base_models": [
                {"model": "lightgbm"},
                {"model": "random_forest", "n_estimators": 10},
            ],
            "meta_model": {"model": "lightgbm"},
        }
        result = submit(SLUG, config, "test_stack")
        assert os.path.isfile(result["submission_file"])

    def test_submission_filename_contains_experiment_id(self, tmp_path, monkeypatch):
        monkeypatch.setattr(InMemoryCompetition, "data_dir",
                            property(lambda self: str(tmp_path)))
        result = submit(SLUG, {"model": "lightgbm"}, "exp_42")
        assert "exp_42" in result["submission_file"]
