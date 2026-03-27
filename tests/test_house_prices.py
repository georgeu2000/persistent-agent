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
    """Generate a minimal house-prices-shaped DataFrame.

    SalePrice has a real linear signal from OverallQual and GrLivArea so
    that models can actually learn something on this tiny dataset.
    """
    rng = np.random.RandomState(42)
    overall_qual = rng.randint(1, 10, n)
    gr_liv_area = rng.randint(600, 3000, n)
    df = pd.DataFrame({
        "Id": range(start_id, start_id + n),
        "OverallQual": overall_qual,
        "GrLivArea": gr_liv_area,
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
        # Real signal: price = 20k * qual + 50 * area + noise
        noise = rng.normal(0, 10000, n)
        df["SalePrice"] = (20000 * overall_qual + 50 * gr_liv_area + noise).clip(50000, 800000).astype(int)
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
    """Use a hardcoded 3-row DataFrame so every expected value is a known
    constant, not a recomputation of the same formula."""

    @pytest.fixture
    def known_df(self):
        """3 rows with hand-picked values for verifiable arithmetic."""
        return pd.DataFrame({
            "TotalBsmtSF": [100, 0, 500],
            "1stFlrSF":    [200, 300, 400],
            "2ndFlrSF":    [300, 0, 100],
            "FullBath":    [2, 1, 0],
            "HalfBath":    [1, 0, 2],
            "BsmtFullBath":[1, 0, 1],
            "BsmtHalfBath":[0, 1, 0],
            "YrSold":      [2009, 2008, 2010],
            "YearBuilt":   [1990, 2000, 1960],
            "YearRemodAdd":[2000, 2005, 1970],
            "OpenPorchSF": [50, 0, 100],
            "EnclosedPorch":[10, 20, 0],
            "3SsnPorch":   [0, 5, 0],
            "ScreenPorch": [0, 0, 30],
            "OverallQual": [7, 5, 9],
            "GrLivArea":   [1500, 800, 2000],
            "LotArea":     [10000, 5000, 20000],
            "Neighborhood":["NAmes", "CollgCr", "OldTown"],
        })

    def _assert_col(self, out, col, expected_values, index):
        """Assert a column matches expected values with correct index alignment."""
        expected = pd.Series(expected_values, index=index, name=col)
        pd.testing.assert_series_equal(out[col], expected, check_names=False)

    def test_total_sf_hardcoded(self, comp, known_df):
        config = {"features": {"aggregations": ["TotalSF"]}}
        out, _ = comp.prepare_features(known_df, config)
        # 100+200+300=600, 0+300+0=300, 500+400+100=1000
        self._assert_col(out, "TotalSF", [600, 300, 1000], known_df.index)

    def test_total_bath_hardcoded(self, comp, known_df):
        config = {"features": {"aggregations": ["TotalBath"]}}
        out, _ = comp.prepare_features(known_df, config)
        # row0: 2 + 0.5*1 + 1 + 0.5*0 = 3.5
        # row1: 1 + 0.5*0 + 0 + 0.5*1 = 1.5
        # row2: 0 + 0.5*2 + 1 + 0.5*0 = 2.0
        self._assert_col(out, "TotalBath", [3.5, 1.5, 2.0], known_df.index)

    def test_total_porch_sf_hardcoded(self, comp, known_df):
        config = {"features": {"aggregations": ["TotalPorchSF"]}}
        out, _ = comp.prepare_features(known_df, config)
        # row0: 50+10+0+0=60, row1: 0+20+5+0=25, row2: 100+0+0+30=130
        self._assert_col(out, "TotalPorchSF", [60, 25, 130], known_df.index)

    def test_house_age_hardcoded(self, comp, known_df):
        config = {"features": {"aggregations": ["HouseAge"]}}
        out, _ = comp.prepare_features(known_df, config)
        # 2009-1990=19, 2008-2000=8, 2010-1960=50
        self._assert_col(out, "HouseAge", [19, 8, 50], known_df.index)

    def test_remod_age_hardcoded(self, comp, known_df):
        config = {"features": {"aggregations": ["RemodAge"]}}
        out, _ = comp.prepare_features(known_df, config)
        # 2009-2000=9, 2008-2005=3, 2010-1970=40
        self._assert_col(out, "RemodAge", [9, 3, 40], known_df.index)

    def test_log_transform_values(self, comp, known_df):
        config = {"features": {"log_transform": ["LotArea"]}}
        out, _ = comp.prepare_features(known_df, config)
        expected = pd.Series(
            [np.log1p(10000), np.log1p(5000), np.log1p(20000)],
            index=known_df.index,
        )
        pd.testing.assert_series_equal(out["LotArea_log"], expected, check_names=False)

    def test_interaction_values(self, comp, known_df):
        config = {"features": {"interactions": [["OverallQual", "GrLivArea"]]}}
        out, _ = comp.prepare_features(known_df, config)
        # 7*1500=10500, 5*800=4000, 9*2000=18000
        self._assert_col(out, "OverallQual_x_GrLivArea", [10500, 4000, 18000], known_df.index)

    def test_polynomial_values(self, comp, known_df):
        config = {"features": {"polynomial": ["OverallQual"]}}
        out, _ = comp.prepare_features(known_df, config)
        # 7^2=49, 5^2=25, 9^2=81
        self._assert_col(out, "OverallQual_sq", [49, 25, 81], known_df.index)

    def test_drop_columns(self, comp, known_df):
        config = {"features": {"drop_columns": ["Neighborhood"]}}
        out, _ = comp.prepare_features(known_df, config)
        assert "Neighborhood" not in out.columns

    def test_original_columns_unchanged(self, comp, known_df):
        """Feature engineering must not mutate the original input columns."""
        config = {"features": {"aggregations": ["TotalSF"], "log_transform": ["LotArea"]}}
        out, _ = comp.prepare_features(known_df, config)
        # Original TotalBsmtSF should be untouched
        self._assert_col(out, "TotalBsmtSF", [100, 0, 500], known_df.index)
        # Original LotArea should still be raw (not logged)
        self._assert_col(out, "LotArea", [10000, 5000, 20000], known_df.index)

    def test_train_and_test_get_same_transforms(self, comp):
        """Same config applied to train and test must produce identical
        engineered column sets."""
        X_train, _, X_test, _ = comp.load_data()
        config = {
            "features": {
                "aggregations": ["TotalSF", "TotalBath"],
                "log_transform": ["GrLivArea"],
                "interactions": [["OverallQual", "GrLivArea"]],
                "polynomial": ["OverallQual"],
            }
        }
        X_tr, X_te = comp.prepare_features(X_train, config, X_test=X_test)
        assert list(X_tr.columns) == list(X_te.columns)

    def test_feature_config_actually_used_by_pipeline(self, comp, monkeypatch):
        """Verify the pipeline actually passes the feature config through.
        Spy on every prepare_features call and assert across all of them."""
        monkeypatch.setattr(
            "solvers.solve.get_competition", lambda slug: comp,
        )
        from solvers.solve import train as _train

        seen_calls = []
        orig_prepare = comp.prepare_features

        def spy_prepare(X_train, config=None, **kwargs):
            result_train, result_test = orig_prepare(X_train, config, **kwargs)
            seen_calls.append(set(result_train.columns))
            return result_train, result_test

        monkeypatch.setattr(comp, "prepare_features", spy_prepare)

        # Run without features
        seen_calls.clear()
        _train(comp.slug, {"model": "ridge", "n_folds": 2})
        assert len(seen_calls) > 0, "prepare_features was never called"
        # No call should contain engineered columns
        for cols in seen_calls:
            assert "TotalSF" not in cols, "TotalSF appeared without feature config"
            assert "GrLivArea_log" not in cols, "GrLivArea_log appeared without feature config"

        # Run with features
        seen_calls.clear()
        _train(comp.slug, {
            "model": "ridge",
            "n_folds": 2,
            "features": {
                "aggregations": ["TotalSF"],
                "log_transform": ["GrLivArea"],
                "drop_columns": ["Neighborhood"],
            },
        })
        assert len(seen_calls) > 0, "prepare_features was never called"
        # Every call should have the engineered columns and the drop applied
        for cols in seen_calls:
            assert "TotalSF" in cols, "TotalSF aggregation was not applied"
            assert "GrLivArea_log" in cols, "log transform was not applied"
            assert "Neighborhood" not in cols, "drop_columns was not applied"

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
        X_out, _ = comp.prepare_features(X_train, config)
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

    def test_hand_calculated_rmsle(self, comp):
        """The pipeline stores y as log1p(price), so comp.score is RMSE in
        log-space which equals RMSLE on raw prices.

        Verify against a hand calculation:
          true prices:  [100000, 200000]
          pred prices:  [110000, 180000]
          log1p(true):  [11.51293, 12.20607]
          log1p(pred):  [11.60824, 12.10072]
          diffs:        [-0.09531, 0.10535]
          squared:      [0.009084, 0.011099]
          mean:         0.010091
          sqrt:         0.10046
        """
        y_true = np.log1p(np.array([100000.0, 200000.0]))
        y_pred = np.log1p(np.array([110000.0, 180000.0]))
        score = comp.score(y_true, y_pred)
        assert score == pytest.approx(0.10046, abs=1e-4)

    def test_score_increases_with_worse_predictions(self, comp):
        """Worse predictions must produce a higher (worse) RMSLE."""
        y_true = np.log1p(np.array([100000.0, 200000.0, 150000.0]))
        y_close = np.log1p(np.array([105000.0, 195000.0, 148000.0]))
        y_far   = np.log1p(np.array([150000.0, 100000.0, 250000.0]))
        assert comp.score(y_true, y_close) < comp.score(y_true, y_far)

    def test_score_nonnegative(self, comp):
        rng = np.random.RandomState(99)
        y_true = rng.uniform(0, 5, 50)
        y_pred = rng.uniform(0, 5, 50)
        assert comp.score(y_true, y_pred) >= 0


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

    def test_model_beats_mean_baseline(self, comp, monkeypatch):
        """A trained model must beat always-predict-the-mean via CV.
        Uses the competition's own splitter to ensure identical folds."""
        monkeypatch.setattr(
            "solvers.solve.get_competition", lambda slug: comp,
        )
        config = {"model": "ridge", "n_folds": 2}
        X_train, y_train, _, _ = comp.load_data()

        # Use the exact same splitter the pipeline uses
        splitter = comp.get_cv_splitter(config)
        groups = comp.get_cv_groups(X_train)
        split_args = (X_train, y_train) if groups is None else (X_train, y_train, groups)

        baseline_scores = []
        for train_idx, val_idx in splitter.split(*split_args):
            y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
            mean_pred = np.full(len(y_val), y_tr.mean())
            baseline_scores.append(comp.score(y_val, mean_pred))
        baseline = float(np.mean(baseline_scores))

        result = train(comp.slug, config)
        assert result["cv_score"] < baseline, (
            f"Model ({result['cv_score']:.4f}) did not beat mean baseline ({baseline:.4f})"
        )

    def test_features_improve_score(self, comp, monkeypatch):
        """Adding informative features should not make the score worse."""
        monkeypatch.setattr(
            "solvers.solve.get_competition", lambda slug: comp,
        )
        bare = train(comp.slug, {"model": "ridge", "n_folds": 2})
        with_features = train(comp.slug, {
            "model": "ridge",
            "n_folds": 2,
            "features": {
                "aggregations": ["TotalSF", "TotalBath", "HouseAge"],
                "interactions": [["OverallQual", "GrLivArea"]],
            },
        })
        # Score is RMSLE (lower=better). On tiny synthetic data extra features
        # can slightly hurt via overfitting, so allow 20% tolerance. What we're
        # really catching is a broken feature pipeline that blows up the score.
        assert with_features["cv_score"] < bare["cv_score"] * 1.20, (
            f"Features made score much worse: {with_features['cv_score']:.4f} vs bare {bare['cv_score']:.4f}"
        )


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

    def test_log1p_expm1_roundtrip(self, comp):
        """format_submission applies expm1. Verify the round-trip:
        log1p(200000) -> format_submission -> should get back 200000."""
        test_ids = pd.Series([1, 2])
        raw_prices = np.array([200000.0, 350000.0])
        preds = np.log1p(raw_prices)  # what the pipeline stores as y
        sub = comp.format_submission(test_ids, preds)
        np.testing.assert_allclose(sub["SalePrice"].values, raw_prices, rtol=1e-10)

    def test_prices_positive(self, comp):
        """Submission prices (expm1 of predictions) should be positive."""
        _, _, _, test_ids = comp.load_data()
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

    def test_y_is_log_transformed(self, comp, house_data_dir):
        """y_train must equal log1p of the raw SalePrice column, not just
        'be in some range'."""
        raw_train = pd.read_csv(house_data_dir / "train.csv")
        _, y_train, _, _ = comp.load_data()
        expected = np.log1p(raw_train["SalePrice"])
        np.testing.assert_allclose(y_train.values, expected.values, rtol=1e-10)

    def test_categoricals_present_in_raw_data(self, comp):
        """load_data returns raw data; categoricals are encoded later in
        prepare_features."""
        X_train, _, _, _ = comp.load_data()
        cat_cols = [c for c in X_train.columns
                    if not pd.api.types.is_numeric_dtype(X_train[c])]
        assert len(cat_cols) > 0, "Expected raw categorical columns from load_data"

    def test_categoricals_encoded_after_prepare(self, comp):
        """prepare_features must encode all categoricals to numeric."""
        X_train, y, X_test, _ = comp.load_data()
        X_train, X_test = comp.prepare_features(X_train, {}, X_test=X_test,
                                                 y_train=y)
        for col in X_train.columns:
            assert pd.api.types.is_numeric_dtype(X_train[col]), \
                f"{col} is not numeric after prepare_features"
        for col in X_test.columns:
            assert pd.api.types.is_numeric_dtype(X_test[col]), \
                f"{col} is not numeric in test after prepare_features"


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


# ---------------------------------------------------------------------------
# 8. Expanded feature engineering
# ---------------------------------------------------------------------------

class TestTargetEncoding:
    @pytest.fixture
    def small_df(self):
        return pd.DataFrame({
            "cat": ["A", "A", "B", "B", "A", "B"],
            "num": [1, 2, 3, 4, 5, 6],
        })

    @pytest.fixture
    def small_y(self):
        return pd.Series([10, 20, 30, 40, 50, 60])

    @pytest.fixture
    def empty_df(self, small_df):
        return small_df.iloc[:0].copy()

    def test_target_encode_creates_column(self, comp, small_df, small_y, empty_df):
        config = {"target_encode": ["cat"]}
        out, _ = comp.apply_feature_config(
            small_df, empty_df, config, y_train=small_y)
        assert "cat_te" in out.columns
        assert pd.api.types.is_numeric_dtype(out["cat_te"])

    def test_target_encode_no_leakage(self, small_df, small_y):
        """LOO encoding: train values differ per row within same category,
        and no row sees its own y in its encoding."""
        from solvers.competitions.base import CompetitionBase

        class _Dummy(CompetitionBase):
            slug = "dummy-te"
            metric_name = "rmse"
            higher_is_better = False
            def load_data(self): pass
            def score(self, y_true, y_pred): pass
            def format_submission(self, ids, preds): pass

        comp = _Dummy()
        empty_df = small_df.iloc[:0].copy()
        # Disable smoothing and noise for exact LOO verification
        config = {"target_encode": ["cat"], "te_smoothing": 0}
        out, _ = comp.apply_feature_config(
            small_df, empty_df, config, y_train=small_y)

        # Group A: indices 0,1,4 with y=[10,20,50]. Sum=80, count=3.
        # LOO for idx 0: (80-10)/(3-1) = 35.0 (+ noise)
        # LOO for idx 1: (80-20)/(3-1) = 30.0 (+ noise)
        # LOO for idx 4: (80-50)/(3-1) = 15.0 (+ noise)
        # Noise is small (0.05 * std), so values should be close
        assert out.loc[0, "cat_te"] == pytest.approx(35.0, abs=2.0)
        assert out.loc[1, "cat_te"] == pytest.approx(30.0, abs=2.0)
        assert out.loc[4, "cat_te"] == pytest.approx(15.0, abs=2.0)
        # Different rows in same category must get different values (LOO property)
        assert out.loc[0, "cat_te"] != out.loc[1, "cat_te"]

    def test_target_encode_different_per_fold(self, comp):
        """TE values differ between folds (proves no global fit)."""
        df = pd.DataFrame({"cat": ["A"] * 20 + ["B"] * 20, "num": range(40)})
        empty_df = df.iloc[:0].copy()
        y1 = pd.Series(np.random.RandomState(1).normal(0, 1, 40))
        y2 = pd.Series(np.random.RandomState(2).normal(0, 1, 40))
        config = {"target_encode": ["cat"]}
        out1, _ = comp.apply_feature_config(df.copy(), empty_df, config, y_train=y1)
        out2, _ = comp.apply_feature_config(df.copy(), empty_df, config, y_train=y2)
        assert not np.allclose(out1["cat_te"].values, out2["cat_te"].values)

    def test_target_encode_no_nans_or_infs(self, comp, small_df, small_y, empty_df):
        config = {"target_encode": ["cat"]}
        out, _ = comp.apply_feature_config(
            small_df, empty_df, config, y_train=small_y)
        assert not out["cat_te"].isna().any()
        assert not np.isinf(out["cat_te"]).any()

    def test_target_encode_val_uses_smoothed_mean(self, comp, small_df, small_y):
        """Validation data gets smoothed category mean (not LOO, no noise)."""
        val_df = pd.DataFrame({"cat": ["A", "B"], "num": [99, 99]})
        config = {"target_encode": ["cat"], "te_smoothing": 0}
        _, out = comp.apply_feature_config(
            small_df, val_df, config, y_train=small_y)

        # With smoothing=0: pure category mean
        # Group A mean: (10+20+50)/3 = 26.667
        # Group B mean: (30+40+60)/3 = 43.333
        assert out.loc[0, "cat_te"] == pytest.approx(80.0 / 3, abs=0.01)
        assert out.loc[1, "cat_te"] == pytest.approx(130.0 / 3, abs=0.01)

    def test_target_encode_unknown_category_gets_global_mean(self, comp, small_df, small_y):
        val_df = pd.DataFrame({"cat": ["C"], "num": [99]})
        config = {"target_encode": ["cat"]}
        _, out = comp.apply_feature_config(
            small_df, val_df, config, y_train=small_y)

        global_mean = small_y.mean()  # 35.0
        assert out.loc[0, "cat_te"] == pytest.approx(global_mean)

    def test_target_encode_warns_on_missing_column(self, comp, small_df, small_y, empty_df):
        """Requesting TE on a missing column warns and skips."""
        import warnings
        config = {"target_encode": ["nonexistent_col"]}
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            out, _ = comp.apply_feature_config(
                small_df, empty_df, config, y_train=small_y)
        assert "nonexistent_col_te" not in out.columns
        assert list(out.columns) == list(small_df.columns)
        assert any("nonexistent_col" in str(warning.message) for warning in w)

    def test_target_encode_empty_test(self, comp, small_df, small_y):
        """TE with an empty test DataFrame should not error."""
        empty_df = small_df.iloc[:0].copy()
        config = {"target_encode": ["cat"]}
        out_train, out_test = comp.apply_feature_config(
            small_df, empty_df, config, y_train=small_y)
        assert "cat_te" in out_train.columns
        assert len(out_test) == 0

    def test_target_encode_multiple_columns(self, comp):
        """TE on multiple categorical columns at once with independent noise."""
        df = pd.DataFrame({
            "cat_a": ["X", "X", "Y", "Y"],
            "cat_b": ["P", "Q", "P", "Q"],
            "num": [1, 2, 3, 4],
        })
        y = pd.Series([10.0, 20.0, 30.0, 40.0])
        empty = df.iloc[:0].copy()
        config = {"target_encode": ["cat_a", "cat_b"]}
        out, _ = comp.apply_feature_config(df, empty, config, y_train=y)
        assert "cat_a_te" in out.columns
        assert "cat_b_te" in out.columns
        assert not out["cat_a_te"].isna().any()
        assert not out["cat_b_te"].isna().any()

    def test_target_encode_noise_independent_across_columns(self, comp):
        """Noise per TE column is independent and order-invariant."""
        # Use identical categories so LOO base values match — any difference
        # between cat_a_te and cat_b_te is purely from noise.
        df = pd.DataFrame({
            "cat_a": ["X", "X", "X", "X"] * 5,
            "cat_b": ["X", "X", "X", "X"] * 5,
            "num": range(20),
        })
        y = pd.Series(np.random.RandomState(0).normal(100, 10, 20))
        empty = df.iloc[:0].copy()

        config_ab = {"target_encode": ["cat_a", "cat_b"]}
        out_ab, _ = comp.apply_feature_config(df.copy(), empty, config_ab, y_train=y)
        # Noise must differ across columns
        assert not np.allclose(out_ab["cat_a_te"].values, out_ab["cat_b_te"].values)

        # Reversed column order must produce identical results (order-invariant)
        config_ba = {"target_encode": ["cat_b", "cat_a"]}
        out_ba, _ = comp.apply_feature_config(df.copy(), empty, config_ba, y_train=y)
        np.testing.assert_array_equal(out_ab["cat_a_te"].values, out_ba["cat_a_te"].values)
        np.testing.assert_array_equal(out_ab["cat_b_te"].values, out_ba["cat_b_te"].values)


class TestAggregationsEval:
    def test_eval_expressions_compute_correctly(self, comp):
        df = pd.DataFrame({
            "TotalBsmtSF": [100, 200],
            "1stFlrSF": [300, 400],
            "2ndFlrSF": [50, 60],
            "YrSold": [2010, 2008],
            "YearBuilt": [1990, 2000],
        })
        empty = df.iloc[:0].copy()
        config = {"aggregations": ["TotalSF", "HouseAge"]}
        out, _ = comp.apply_feature_config(df, empty, config)
        assert out.loc[0, "TotalSF"] == pytest.approx(450)
        assert out.loc[1, "TotalSF"] == pytest.approx(660)
        assert out.loc[0, "HouseAge"] == pytest.approx(20)
        assert out.loc[1, "HouseAge"] == pytest.approx(8)

    def test_dict_aggregation_with_custom_expression(self, comp):
        df = pd.DataFrame({"OverallQual": [7, 5], "GrLivArea": [1500, 800]})
        empty = df.iloc[:0].copy()
        config = {"aggregations": {"QualPerSF": "OverallQual / GrLivArea"}}
        out, _ = comp.apply_feature_config(df, empty, config)
        assert out.loc[0, "QualPerSF"] == pytest.approx(7.0 / 1500)
        assert out.loc[1, "QualPerSF"] == pytest.approx(5.0 / 800)


class TestOutlierFilter:
    def test_outlier_filter_removes_rows_train_only(self, comp):
        df = pd.DataFrame({
            "GrLivArea": [1000, 5000, 2000],
            "OverallQual": [5, 7, 8],
        })
        test_df = pd.DataFrame({
            "GrLivArea": [6000, 7000],
            "OverallQual": [3, 4],
        })
        config = {"outlier_filter": "GrLivArea < 4000"}

        # Train should filter, test should not
        out_train, out_test = comp.apply_feature_config(
            df, test_df, config)
        assert len(out_train) == 2
        assert 5000 not in out_train["GrLivArea"].values
        assert len(out_test) == 2  # test rows preserved

    def test_outlier_filter_y_alignment(self, comp):
        df = pd.DataFrame({
            "GrLivArea": [1000, 5000, 2000],
            "OverallQual": [5, 7, 8],
        })
        empty = df.iloc[:0].copy()
        y = pd.Series([10, 20, 30])
        config = {"outlier_filter": "GrLivArea < 4000"}
        out, _ = comp.apply_feature_config(
            df, empty, config, y_train=y)
        y_aligned = y.loc[out.index]
        assert list(y_aligned.values) == [10, 30]


class TestImputation:
    def test_imputation_median(self, comp):
        df = pd.DataFrame({
            "a": [1.0, np.nan, 3.0, 5.0],
            "b": [10.0, 20.0, np.nan, 40.0],
        })
        empty = df.iloc[:0].copy()
        config = {"imputation": "median"}
        out, _ = comp.apply_feature_config(df, empty, config)
        assert not out.isna().any().any()
        # Median of a=[1,3,5] is 3.0
        assert out.loc[1, "a"] == pytest.approx(3.0)

    def test_imputation_val_uses_fitted(self, comp):
        train_df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
        val_df = pd.DataFrame({"a": [np.nan]})
        config = {"imputation": "median"}
        _, out = comp.apply_feature_config(train_df, val_df, config)
        # Train median of [1,2,3] is 2.0
        assert out.loc[0, "a"] == pytest.approx(2.0)


class TestPostProcess:
    def test_clip(self, comp):
        preds = np.array([5.0, 15.0, 25.0])
        result = comp.apply_post_process(preds, {"post_process": {"clip": [10, 20]}})
        np.testing.assert_array_equal(result, [10.0, 15.0, 20.0])

    def test_exp(self, comp):
        preds = np.array([0.0, 1.0, 2.0])
        result = comp.apply_post_process(preds, {"post_process": {"exp": True}})
        np.testing.assert_allclose(result, np.expm1(preds))

    def test_no_post_process(self, comp):
        preds = np.array([1.0, 2.0])
        result = comp.apply_post_process(preds, {})
        np.testing.assert_array_equal(result, preds)

    def test_exp_uses_expm1_not_exp(self, comp):
        """Verify expm1 (inverse of log1p), not exp."""
        preds = np.array([1.0])
        result = comp.apply_post_process(preds, {"post_process": {"exp": True}})
        assert result[0] == pytest.approx(np.expm1(1.0))
        assert result[0] != pytest.approx(np.exp(1.0))

    def test_clip_and_exp_combined(self, comp):
        preds = np.array([0.5, 1.5, 2.5])
        result = comp.apply_post_process(preds, {
            "post_process": {"clip": [1.0, 2.0], "exp": True}
        })
        # Clip first, then exp
        clipped = np.clip(preds, 1.0, 2.0)
        expected = np.expm1(clipped)
        np.testing.assert_allclose(result, expected)


# ---------------------------------------------------------------------------
# 9. Edge cases and leakage tests
# ---------------------------------------------------------------------------

class TestOutlierFilterEdgeCases:
    def test_outlier_filter_with_target_reference(self, comp):
        df = pd.DataFrame({"GrLivArea": [1000, 2000, 3000]})
        empty = df.iloc[:0].copy()
        y = pd.Series([10, 20, 30])
        config = {"outlier_filter": "_target < 25"}
        out, _ = comp.apply_feature_config(df, empty, config, y_train=y)
        assert len(out) == 2
        assert list(out["GrLivArea"].values) == [1000, 2000]
        # _target column must not leak into output
        assert "_target" not in out.columns

    def test_outlier_filter_never_applied_to_test(self, comp):
        train_df = pd.DataFrame({"GrLivArea": [1000]})
        test_df = pd.DataFrame({"GrLivArea": [5000, 6000]})
        config = {"outlier_filter": "GrLivArea < 4000"}
        _, out = comp.apply_feature_config(train_df, test_df, config)
        assert len(out) == 2


class TestRowFilterEdgeCases:
    def test_row_filter_train_only(self, comp):
        df = pd.DataFrame({"SaleCondition": [0, 1, 0], "num": [10, 20, 30]})
        empty = df.iloc[:0].copy()
        config = {"row_filter": "SaleCondition == 0"}
        out_train, out_test = comp.apply_feature_config(df, df, config)
        assert len(out_train) == 2
        assert len(out_test) == 3  # test rows never filtered

    def test_filter_removing_all_rows_raises(self, comp):
        """Filters that empty the training set must raise, not silently pass."""
        df = pd.DataFrame({"x": [1, 2, 3]})
        empty = df.iloc[:0].copy()
        config = {"row_filter": "x > 100"}
        with pytest.raises(ValueError, match="All training rows removed"):
            comp.apply_feature_config(df, empty, config)

    def test_outlier_filter_removing_all_rows_raises(self, comp):
        df = pd.DataFrame({"x": [1, 2, 3]})
        empty = df.iloc[:0].copy()
        y = pd.Series([10, 20, 30])
        config = {"outlier_filter": "_target > 1000"}
        with pytest.raises(ValueError, match="All training rows removed"):
            comp.apply_feature_config(df, empty, config, y_train=y)

    def test_string_filter_on_encoded_column_raises(self, comp):
        """row_filter with string comparison on ordinally-encoded (numeric)
        column matches nothing and should raise, not silently empty the set."""
        df = pd.DataFrame({"SaleCondition": [0.0, 1.0, 2.0], "x": [1, 2, 3]})
        empty = df.iloc[:0].copy()
        config = {"row_filter": "SaleCondition == 'Normal'"}
        with pytest.raises(ValueError, match="All training rows removed"):
            comp.apply_feature_config(df, empty, config)

    def test_combined_filters_removing_all_rows_raises(self, comp):
        """Outlier + row filter that together empty the set should raise."""
        df = pd.DataFrame({"x": [1, 2, 10], "cat": [0, 0, 1]})
        empty = df.iloc[:0].copy()
        y = pd.Series([5.0, 6.0, 50.0])
        config = {"outlier_filter": "_target < 10", "row_filter": "cat == 1"}
        with pytest.raises(ValueError, match="All training rows removed"):
            comp.apply_feature_config(df, empty, config, y_train=y)

    def test_error_message_includes_filter_expressions(self, comp):
        """The ValueError message should name the active filters for debugging."""
        df = pd.DataFrame({"x": [1, 2, 3]})
        empty = df.iloc[:0].copy()
        config = {"row_filter": "x > 100"}
        with pytest.raises(ValueError, match="row_filter="):
            comp.apply_feature_config(df, empty, config)


class TestAggregationsEdgeCases:
    def test_backtick_column_names(self, comp):
        """Columns starting with digits require backticks in eval."""
        df = pd.DataFrame({"TotalBsmtSF": [100], "1stFlrSF": [200], "2ndFlrSF": [50]})
        empty = df.iloc[:0].copy()
        config = {"aggregations": ["TotalSF"]}
        out, _ = comp.apply_feature_config(df, empty, config)
        assert out.loc[0, "TotalSF"] == pytest.approx(350)

    def test_division_by_zero_produces_inf_then_cleaned(self, comp):
        """Division by zero in eval → inf → cleaned to 0 by new_cols cleanup."""
        df = pd.DataFrame({"a": [10, 20], "b": [2, 0]})
        empty = df.iloc[:0].copy()
        config = {"aggregations": {"ratio": "a / b"}}
        out, _ = comp.apply_feature_config(df, empty, config)
        assert "ratio" in out.columns
        # inf should be cleaned to 0
        assert out.loc[1, "ratio"] == pytest.approx(0.0)

    def test_expression_referencing_nonexistent_column_skipped(self, comp):
        df = pd.DataFrame({"a": [1, 2]})
        empty = df.iloc[:0].copy()
        config = {"aggregations": {"bad": "nonexistent_col + 1"}}
        out, _ = comp.apply_feature_config(df, empty, config)
        # Expression should fail silently, column not added
        assert "bad" not in out.columns


class TestImputationEdgeCases:
    def test_imputation_zero_strategy(self, comp):
        df = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
        empty = df.iloc[:0].copy()
        config = {"imputation": "zero"}
        out, _ = comp.apply_feature_config(df, empty, config)
        assert out.loc[1, "a"] == pytest.approx(0.0)

    def test_imputation_knn(self, comp):
        df = pd.DataFrame({
            "a": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0],
            "b": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        })
        empty = df.iloc[:0].copy()
        config = {"imputation": "knn"}
        out, _ = comp.apply_feature_config(df, empty, config)
        assert not out["a"].isna().any()


class TestLogTransformEdgeCases:
    def test_log_handles_zeros(self, comp):
        df = pd.DataFrame({"x": [0, 100, 0]})
        empty = df.iloc[:0].copy()
        config = {"log_transform": ["x"]}
        out, _ = comp.apply_feature_config(df, empty, config)
        assert out.loc[0, "x_log"] == pytest.approx(0.0)  # log1p(0) = 0
        assert "x" in out.columns  # original preserved

    def test_log_creates_new_column_not_overwrite(self, comp):
        df = pd.DataFrame({"x": [100, 200]})
        empty = df.iloc[:0].copy()
        config = {"log_transform": ["x"]}
        out, _ = comp.apply_feature_config(df, empty, config)
        assert out.loc[0, "x"] == 100  # original unchanged
        assert out.loc[0, "x_log"] == pytest.approx(np.log1p(100))


# ---------------------------------------------------------------------------
# 10. E2E pipeline tests with real data
# ---------------------------------------------------------------------------

class TestE2EPipeline:
    """End-to-end tests using real house prices data fixtures."""

    def test_e2e_baseline(self, comp, monkeypatch):
        monkeypatch.setattr("solvers.solve.get_competition", lambda slug: comp)
        result = train(comp.slug, {"model": "ridge", "n_folds": 2})
        assert 0.05 < result["cv_score"] < 0.5

    def test_e2e_target_encoding(self, comp, monkeypatch):
        monkeypatch.setattr("solvers.solve.get_competition", lambda slug: comp)
        result = train(comp.slug, {
            "model": "ridge", "n_folds": 2,
            "features": {"target_encode": ["Neighborhood"]}
        })
        assert 0.05 < result["cv_score"] < 0.5

    def test_e2e_outlier_filter(self, comp, monkeypatch):
        monkeypatch.setattr("solvers.solve.get_competition", lambda slug: comp)
        result = train(comp.slug, {
            "model": "ridge", "n_folds": 2,
            "features": {"outlier_filter": "GrLivArea < 4000"}
        })
        assert 0.05 < result["cv_score"] < 0.5

    def test_e2e_imputation(self, comp, monkeypatch):
        monkeypatch.setattr("solvers.solve.get_competition", lambda slug: comp)
        result = train(comp.slug, {
            "model": "ridge", "n_folds": 2,
            "features": {"imputation": "median"}
        })
        assert 0.05 < result["cv_score"] < 0.5

    def test_e2e_dict_aggregations(self, comp, monkeypatch):
        monkeypatch.setattr("solvers.solve.get_competition", lambda slug: comp)
        result = train(comp.slug, {
            "model": "ridge", "n_folds": 2,
            "features": {"aggregations": {"QualArea": "OverallQual * GrLivArea"}}
        })
        assert 0.05 < result["cv_score"] < 0.5

    def test_e2e_post_process_clip(self, comp, monkeypatch):
        monkeypatch.setattr("solvers.solve.get_competition", lambda slug: comp)
        result = train(comp.slug, {
            "model": "ridge", "n_folds": 2,
            "features": {"post_process": {"clip": [10, 14]}}
        })
        assert 0.05 < result["cv_score"] < 0.5

    def test_e2e_full_feature_combo(self, comp, monkeypatch):
        monkeypatch.setattr("solvers.solve.get_competition", lambda slug: comp)
        result = train(comp.slug, {
            "model": "ridge", "n_folds": 2,
            "features": {
                "target_encode": ["Neighborhood"],
                "outlier_filter": "GrLivArea < 4000",
                "aggregations": ["TotalSF", "TotalBath"],
                "log_transform": ["GrLivArea", "LotArea"],
                "interactions": [["OverallQual", "GrLivArea"]],
                "imputation": "median",
            }
        })
        assert 0.05 < result["cv_score"] < 0.5

    def test_e2e_string_row_filter_on_categorical(self, comp, monkeypatch):
        """String row_filter on a categorical column should work through
        the full pipeline — encoding must happen after filters."""
        monkeypatch.setattr("solvers.solve.get_competition", lambda slug: comp)
        result = train(comp.slug, {
            "model": "ridge", "n_folds": 2,
            "features": {"row_filter": "Neighborhood == 'NAmes'"},
        })
        assert 0.05 < result["cv_score"] < 1.0

    def test_e2e_stacking_with_string_row_filter(self, comp, monkeypatch):
        """Stacking with a string row_filter on categorical column should work."""
        monkeypatch.setattr("solvers.solve.get_competition", lambda slug: comp)
        result = train(comp.slug, {
            "model": "stacking",
            "n_folds": 2,
            "base_models": [{"model": "ridge"}],
            "meta_model": {"model": "ridge"},
            "features": {"row_filter": "Neighborhood == 'NAmes'"},
        })
        assert 0.05 < result["cv_score"] < 1.0

    def test_e2e_submission_with_features(self, comp, monkeypatch, tmp_path):
        monkeypatch.setattr("solvers.solve.get_competition", lambda slug: comp)
        monkeypatch.setattr(
            HousePricesCompetition, "data_dir",
            property(lambda self: str(tmp_path)),
        )
        train_df = _make_house_df(60, start_id=1, include_target=True)
        test_df = _make_house_df(20, start_id=1001, include_target=False)
        train_df.to_csv(tmp_path / "train.csv", index=False)
        test_df.to_csv(tmp_path / "test.csv", index=False)

        result = submit(comp.slug, {
            "model": "ridge",
            "features": {
                "target_encode": ["Neighborhood"],
                "aggregations": ["TotalSF"],
                "log_transform": ["GrLivArea"],
            }
        }, "e2e_test")
        sub = pd.read_csv(result["submission_file"])
        assert len(sub) == 20
        assert not sub.isnull().any().any()
        assert (sub["SalePrice"] > 0).all()


# ---------------------------------------------------------------------------
# 11. Combined train+test feature engineering tests
# ---------------------------------------------------------------------------

class TestCombinedFeatureEngineering:
    """Verify that X-only transforms use combined data and target-dependent
    transforms use only train labels."""

    def test_log_transform_identical_values(self, comp):
        """Log transforms produce identical values for same input regardless
        of whether computed on train-only or combined."""
        train = pd.DataFrame({"x": [100, 200, 300]})
        test = pd.DataFrame({"x": [100, 400]})
        config = {"log_transform": ["x"]}

        # Combined
        out_train, out_test = comp.apply_feature_config(train, test, config)

        # Train-only (no test)
        empty = train.iloc[:0].copy()
        out_solo, _ = comp.apply_feature_config(train, empty, config)

        # Same input → same output (log1p is pointwise, not distribution-dependent)
        pd.testing.assert_series_equal(
            out_train["x_log"], out_solo["x_log"], check_names=False)

        # Test values are correct
        assert out_test.loc[0, "x_log"] == pytest.approx(np.log1p(100))
        assert out_test.loc[1, "x_log"] == pytest.approx(np.log1p(400))

    def test_target_encoding_uses_only_train_labels(self, comp):
        """Target encoding means must use only train labels, not test data."""
        from solvers.competitions.base import CompetitionBase

        class _Dummy(CompetitionBase):
            slug = "dummy-combined"
            metric_name = "rmse"
            higher_is_better = False
            def load_data(self): pass
            def score(self, y_true, y_pred): pass
            def format_submission(self, ids, preds): pass

        c = _Dummy()
        train = pd.DataFrame({"cat": ["A", "A", "B", "B"], "num": [1, 2, 3, 4]})
        test = pd.DataFrame({"cat": ["A", "B", "A"], "num": [5, 6, 7]})
        y_train = pd.Series([10.0, 20.0, 30.0, 40.0])
        config = {"target_encode": ["cat"], "te_smoothing": 0}

        _, out_test = c.apply_feature_config(
            train, test, config, y_train=y_train)

        # Group A train mean: (10+20)/2 = 15.0
        # Group B train mean: (30+40)/2 = 35.0
        # With smoothing=0, test should get pure train means
        assert out_test.loc[0, "cat_te"] == pytest.approx(15.0, abs=0.01)
        assert out_test.loc[1, "cat_te"] == pytest.approx(35.0, abs=0.01)
        assert out_test.loc[2, "cat_te"] == pytest.approx(15.0, abs=0.01)

    def test_imputation_fitted_on_train_applied_to_test(self, comp):
        """Imputation must be fitted on train and applied consistently to test."""
        train = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [10.0, 20.0, 30.0]})
        test = pd.DataFrame({"a": [np.nan], "b": [np.nan]})
        config = {"imputation": "median"}

        _, out_test = comp.apply_feature_config(train, test, config)
        # Train median of a=[1,2,3] is 2.0; b=[10,20,30] is 20.0
        assert out_test.loc[0, "a"] == pytest.approx(2.0)
        assert out_test.loc[0, "b"] == pytest.approx(20.0)

    def test_no_test_labels_used(self, comp):
        """Verify no test labels are used anywhere — test has no y."""
        from solvers.competitions.base import CompetitionBase

        class _Dummy(CompetitionBase):
            slug = "dummy-noleak"
            metric_name = "rmse"
            higher_is_better = False
            def load_data(self): pass
            def score(self, y_true, y_pred): pass
            def format_submission(self, ids, preds): pass

        c = _Dummy()
        train = pd.DataFrame({"cat": ["A", "B", "A"], "num": [1, 2, 3]})
        test = pd.DataFrame({"cat": ["A", "B"], "num": [4, 5]})
        y_train = pd.Series([10.0, 20.0, 30.0])
        config = {
            "target_encode": ["cat"],
            "log_transform": ["num"],
            "te_smoothing": 0,
        }

        # TE means should be identical regardless of test content
        test_alt = pd.DataFrame({"cat": ["B", "A", "B", "B"], "num": [9, 9, 9, 9]})
        _, out1 = c.apply_feature_config(train, test, config, y_train=y_train)
        _, out2 = c.apply_feature_config(train, test_alt, config, y_train=y_train)

        # Group A train mean: (10+30)/2 = 20.0; Group B: 20.0
        # With smoothing=0, both should give same means for same categories
        assert out1.loc[0, "cat_te"] == pytest.approx(20.0, abs=0.01)  # A
        assert out2.loc[1, "cat_te"] == pytest.approx(20.0, abs=0.01)  # A

    def test_combined_transforms_applied_to_both(self, comp):
        """Aggregations, interactions, polynomial computed on combined data."""
        train = pd.DataFrame({
            "OverallQual": [7, 5],
            "GrLivArea": [1500, 800],
        })
        test = pd.DataFrame({
            "OverallQual": [9],
            "GrLivArea": [2000],
        })
        config = {
            "interactions": [["OverallQual", "GrLivArea"]],
            "polynomial": ["OverallQual"],
        }
        out_train, out_test = comp.apply_feature_config(train, test, config)

        # Train values
        assert out_train.loc[0, "OverallQual_x_GrLivArea"] == 7 * 1500
        assert out_train.loc[1, "OverallQual_sq"] == 25

        # Test values
        assert out_test.loc[0, "OverallQual_x_GrLivArea"] == 9 * 2000
        assert out_test.loc[0, "OverallQual_sq"] == 81

        # Same columns
        assert list(out_train.columns) == list(out_test.columns)
