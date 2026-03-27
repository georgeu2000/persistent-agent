"""Characterization tests for apply_feature_config and apply_post_process.

These test the feature engineering pipeline directly using minimal fixtures,
independent of any specific competition plugin. They lock down exact behavior
before the extraction refactor.
"""
import pytest
import numpy as np
import pandas as pd

from solvers.competitions.base import CompetitionBase


# ---------------------------------------------------------------------------
# Minimal competition fixture for testing feature engineering
# ---------------------------------------------------------------------------

class FeatureTestCompetition(CompetitionBase):
    slug = "feature-test"
    metric_name = "rmse"
    higher_is_better = False

    def load_data(self):
        return pd.DataFrame(), pd.Series(dtype=float), pd.DataFrame(), pd.Series(dtype=int)

    def score(self, y_true, y_pred):
        return float(np.mean((y_true - y_pred) ** 2))

    def format_submission(self, test_ids, predictions):
        return pd.DataFrame({"id": test_ids, "pred": predictions})

    def feature_space(self):
        return {
            "aggregations": {
                "a_plus_b": "a + b",
                "a_times_b": "a * b",
            },
        }


@pytest.fixture
def comp():
    return FeatureTestCompetition()


@pytest.fixture
def train_test():
    """Minimal train/test pair with known values."""
    rng = np.random.RandomState(42)
    X_train = pd.DataFrame({
        "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        "b": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
        "c": [100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0],
        "cat": ["x", "x", "y", "y", "z", "z", "x", "y"],
    })
    y_train = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    X_test = pd.DataFrame({
        "a": [9.0, 10.0],
        "b": [90.0, 100.0],
        "c": [900.0, 1000.0],
        "cat": ["x", "w"],  # "w" is unseen category
    })
    return X_train, X_test, y_train


# ---------------------------------------------------------------------------
# Empty / null config
# ---------------------------------------------------------------------------

class TestEmptyConfig:
    def test_none_config_returns_copies(self, comp, train_test):
        X_train, X_test, _ = train_test
        out_train, out_test = comp.apply_feature_config(X_train, X_test, None)
        pd.testing.assert_frame_equal(out_train, X_train)
        pd.testing.assert_frame_equal(out_test, X_test)

    def test_empty_dict_returns_copies(self, comp, train_test):
        X_train, X_test, _ = train_test
        out_train, out_test = comp.apply_feature_config(X_train, X_test, {})
        pd.testing.assert_frame_equal(out_train, X_train)
        pd.testing.assert_frame_equal(out_test, X_test)

    def test_empty_config_returns_originals(self, comp, train_test):
        """Empty config short-circuits and returns the same objects."""
        X_train, X_test, _ = train_test
        out_train, out_test = comp.apply_feature_config(X_train, X_test, {})
        assert out_train is X_train
        assert out_test is X_test

    def test_nonempty_config_returns_copies(self, comp, train_test):
        X_train, X_test, _ = train_test
        out_train, out_test = comp.apply_feature_config(
            X_train, X_test, {"log_transform": ["a"]})
        assert out_train is not X_train
        assert out_test is not X_test


# ---------------------------------------------------------------------------
# Imputation
# ---------------------------------------------------------------------------

class TestImputation:
    def test_median_fills_nans(self, comp):
        X_train = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0], "b": [10.0, 20.0, 30.0, 40.0]})
        X_test = pd.DataFrame({"a": [np.nan, 6.0], "b": [50.0, np.nan]})
        out_train, out_test = comp.apply_feature_config(
            X_train, X_test, {"imputation": "median"})
        assert not out_train["a"].isna().any()
        assert not out_test["a"].isna().any()
        assert not out_test["b"].isna().any()

    def test_median_fit_on_train(self, comp):
        """Imputer should be fit on train values, applied to test."""
        X_train = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan]})
        X_test = pd.DataFrame({"a": [np.nan]})
        out_train, out_test = comp.apply_feature_config(
            X_train, X_test, {"imputation": "median"})
        # median of [1, 2, 3] is 2.0
        assert out_test["a"].iloc[0] == pytest.approx(2.0)

    def test_zero_strategy(self, comp):
        X_train = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
        X_test = pd.DataFrame({"a": [np.nan]})
        out_train, out_test = comp.apply_feature_config(
            X_train, X_test, {"imputation": "zero"})
        assert out_train["a"].iloc[1] == 0.0
        assert out_test["a"].iloc[0] == 0.0

    def test_knn_strategy(self, comp):
        X_train = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, np.nan, 6.0]})
        X_test = pd.DataFrame({"a": [np.nan]})
        out_train, out_test = comp.apply_feature_config(
            X_train, X_test, {"imputation": "knn"})
        assert not out_train["a"].isna().any()
        assert not out_test["a"].isna().any()

    def test_only_numeric_columns_imputed(self, comp):
        X_train = pd.DataFrame({"a": [1.0, np.nan], "cat": ["x", "y"]})
        X_test = pd.DataFrame({"a": [np.nan], "cat": ["z"]})
        out_train, out_test = comp.apply_feature_config(
            X_train, X_test, {"imputation": "median"})
        assert not out_train["a"].isna().any()
        assert out_train["cat"].tolist() == ["x", "y"]


# ---------------------------------------------------------------------------
# Outlier filter
# ---------------------------------------------------------------------------

class TestOutlierFilter:
    def test_removes_rows_from_train_only(self, comp, train_test):
        X_train, X_test, _ = train_test
        config = {"outlier_filter": "a <= 5"}
        out_train, out_test = comp.apply_feature_config(X_train, X_test, config)
        assert len(out_train) == 5
        assert len(out_test) == len(X_test)

    def test_never_applied_to_test(self, comp, train_test):
        X_train, X_test, _ = train_test
        config = {"outlier_filter": "a <= 5"}
        out_train, out_test = comp.apply_feature_config(X_train, X_test, config)
        pd.testing.assert_frame_equal(out_test, X_test)

    def test_bad_expression_silently_skipped(self, comp, train_test):
        X_train, X_test, _ = train_test
        config = {"outlier_filter": "nonexistent_col > 0"}
        out_train, out_test = comp.apply_feature_config(X_train, X_test, config)
        assert len(out_train) == len(X_train)

    def test_target_reference_in_expression(self, comp, train_test):
        X_train, X_test, y_train = train_test
        config = {"outlier_filter": "_target < 7"}
        out_train, _ = comp.apply_feature_config(
            X_train, X_test, config, y_train=y_train)
        assert len(out_train) < len(X_train)
        # _target column should not remain
        assert "_target" not in out_train.columns


# ---------------------------------------------------------------------------
# Row filter
# ---------------------------------------------------------------------------

class TestRowFilter:
    def test_train_only(self, comp, train_test):
        X_train, X_test, _ = train_test
        config = {"row_filter": "a >= 3"}
        out_train, out_test = comp.apply_feature_config(X_train, X_test, config)
        assert len(out_train) == 6
        assert len(out_test) == len(X_test)

    def test_bad_expression_silently_skipped(self, comp, train_test):
        X_train, X_test, _ = train_test
        config = {"row_filter": "bad!syntax"}
        out_train, _ = comp.apply_feature_config(X_train, X_test, config)
        assert len(out_train) == len(X_train)


# ---------------------------------------------------------------------------
# Aggregations
# ---------------------------------------------------------------------------

class TestAggregations:
    def test_dict_format(self, comp, train_test):
        X_train, X_test, _ = train_test
        config = {"aggregations": {"sum_ab": "a + b"}}
        out_train, out_test = comp.apply_feature_config(X_train, X_test, config)
        assert "sum_ab" in out_train.columns
        assert "sum_ab" in out_test.columns
        np.testing.assert_allclose(out_train["sum_ab"], X_train["a"] + X_train["b"])

    def test_list_format_looks_up_feature_space(self, comp, train_test):
        X_train, X_test, _ = train_test
        config = {"aggregations": ["a_plus_b"]}
        out_train, out_test = comp.apply_feature_config(X_train, X_test, config)
        assert "a_plus_b" in out_train.columns
        np.testing.assert_allclose(out_train["a_plus_b"], X_train["a"] + X_train["b"])

    def test_list_format_ignores_unknown_names(self, comp, train_test):
        X_train, X_test, _ = train_test
        config = {"aggregations": ["nonexistent_agg"]}
        out_train, _ = comp.apply_feature_config(X_train, X_test, config)
        assert "nonexistent_agg" not in out_train.columns

    def test_failing_expression_skipped(self, comp, train_test):
        X_train, X_test, _ = train_test
        config = {"aggregations": {"bad": "nonexistent / 0"}}
        out_train, _ = comp.apply_feature_config(X_train, X_test, config)
        assert "bad" not in out_train.columns

    def test_applied_to_both_train_and_test(self, comp, train_test):
        X_train, X_test, _ = train_test
        config = {"aggregations": {"sum_ab": "a + b"}}
        out_train, out_test = comp.apply_feature_config(X_train, X_test, config)
        np.testing.assert_allclose(out_test["sum_ab"], X_test["a"] + X_test["b"])


# ---------------------------------------------------------------------------
# Log transforms
# ---------------------------------------------------------------------------

class TestLogTransform:
    def test_creates_log_column(self, comp, train_test):
        X_train, X_test, _ = train_test
        config = {"log_transform": ["a"]}
        out_train, out_test = comp.apply_feature_config(X_train, X_test, config)
        assert "a_log" in out_train.columns
        assert "a_log" in out_test.columns

    def test_uses_log1p(self, comp, train_test):
        X_train, X_test, _ = train_test
        config = {"log_transform": ["a"]}
        out_train, _ = comp.apply_feature_config(X_train, X_test, config)
        expected = np.log1p(X_train["a"].clip(lower=0))
        np.testing.assert_allclose(out_train["a_log"], expected)

    def test_handles_zeros(self, comp):
        X_train = pd.DataFrame({"a": [0.0, 1.0, 2.0]})
        X_test = pd.DataFrame({"a": [0.0]})
        out_train, _ = comp.apply_feature_config(X_train, X_test, {"log_transform": ["a"]})
        assert out_train["a_log"].iloc[0] == pytest.approx(np.log1p(0))

    def test_skips_nonexistent_column(self, comp, train_test):
        X_train, X_test, _ = train_test
        config = {"log_transform": ["nonexistent"]}
        out_train, _ = comp.apply_feature_config(X_train, X_test, config)
        assert "nonexistent_log" not in out_train.columns

    def test_skips_non_numeric_column(self, comp, train_test):
        X_train, X_test, _ = train_test
        config = {"log_transform": ["cat"]}
        out_train, _ = comp.apply_feature_config(X_train, X_test, config)
        assert "cat_log" not in out_train.columns

    def test_original_column_preserved(self, comp, train_test):
        X_train, X_test, _ = train_test
        orig = X_train["a"].copy()
        config = {"log_transform": ["a"]}
        out_train, _ = comp.apply_feature_config(X_train, X_test, config)
        pd.testing.assert_series_equal(out_train["a"], orig, check_names=True)


# ---------------------------------------------------------------------------
# Interactions
# ---------------------------------------------------------------------------

class TestInteractions:
    def test_creates_interaction_column(self, comp, train_test):
        X_train, X_test, _ = train_test
        config = {"interactions": [["a", "b"]]}
        out_train, out_test = comp.apply_feature_config(X_train, X_test, config)
        assert "a_x_b" in out_train.columns
        assert "a_x_b" in out_test.columns

    def test_values_are_product(self, comp, train_test):
        X_train, X_test, _ = train_test
        config = {"interactions": [["a", "b"]]}
        out_train, _ = comp.apply_feature_config(X_train, X_test, config)
        np.testing.assert_allclose(out_train["a_x_b"], X_train["a"] * X_train["b"])

    def test_skips_missing_column(self, comp, train_test):
        X_train, X_test, _ = train_test
        config = {"interactions": [["a", "nonexistent"]]}
        out_train, _ = comp.apply_feature_config(X_train, X_test, config)
        assert "a_x_nonexistent" not in out_train.columns

    def test_skips_non_numeric(self, comp, train_test):
        X_train, X_test, _ = train_test
        config = {"interactions": [["a", "cat"]]}
        out_train, _ = comp.apply_feature_config(X_train, X_test, config)
        assert "a_x_cat" not in out_train.columns


# ---------------------------------------------------------------------------
# Polynomial
# ---------------------------------------------------------------------------

class TestPolynomial:
    def test_creates_squared_column(self, comp, train_test):
        X_train, X_test, _ = train_test
        config = {"polynomial": ["a"]}
        out_train, out_test = comp.apply_feature_config(X_train, X_test, config)
        assert "a_sq" in out_train.columns
        assert "a_sq" in out_test.columns

    def test_values_are_squared(self, comp, train_test):
        X_train, X_test, _ = train_test
        config = {"polynomial": ["a"]}
        out_train, _ = comp.apply_feature_config(X_train, X_test, config)
        np.testing.assert_allclose(out_train["a_sq"], X_train["a"] ** 2)

    def test_skips_non_numeric(self, comp, train_test):
        X_train, X_test, _ = train_test
        config = {"polynomial": ["cat"]}
        out_train, _ = comp.apply_feature_config(X_train, X_test, config)
        assert "cat_sq" not in out_train.columns


# ---------------------------------------------------------------------------
# Drop columns
# ---------------------------------------------------------------------------

class TestDropColumns:
    def test_removes_listed_columns(self, comp, train_test):
        X_train, X_test, _ = train_test
        config = {"drop_columns": ["c"]}
        out_train, out_test = comp.apply_feature_config(X_train, X_test, config)
        assert "c" not in out_train.columns
        assert "c" not in out_test.columns

    def test_ignores_nonexistent_columns(self, comp, train_test):
        X_train, X_test, _ = train_test
        config = {"drop_columns": ["nonexistent"]}
        out_train, _ = comp.apply_feature_config(X_train, X_test, config)
        assert len(out_train.columns) == len(X_train.columns)


# ---------------------------------------------------------------------------
# Target encoding
# ---------------------------------------------------------------------------

class TestTargetEncoding:
    def test_creates_te_column(self, comp, train_test):
        X_train, X_test, y_train = train_test
        config = {"target_encode": ["cat"]}
        out_train, out_test = comp.apply_feature_config(
            X_train, X_test, config, y_train=y_train)
        assert "cat_te" in out_train.columns
        assert "cat_te" in out_test.columns

    def test_unknown_category_gets_global_mean(self, comp, train_test):
        X_train, X_test, y_train = train_test
        config = {"target_encode": ["cat"]}
        _, out_test = comp.apply_feature_config(
            X_train, X_test, config, y_train=y_train)
        global_mean = float(y_train.mean())
        # "w" is unseen in training
        w_row = out_test[X_test["cat"] == "w"]
        assert w_row["cat_te"].iloc[0] == pytest.approx(global_mean, abs=0.5)

    def test_requires_y_train(self, comp, train_test):
        """Without y_train, target encoding should be skipped."""
        X_train, X_test, _ = train_test
        config = {"target_encode": ["cat"]}
        out_train, _ = comp.apply_feature_config(X_train, X_test, config)
        assert "cat_te" not in out_train.columns

    def test_skips_nonexistent_column(self, comp, train_test):
        X_train, X_test, y_train = train_test
        config = {"target_encode": ["nonexistent"]}
        out_train, _ = comp.apply_feature_config(
            X_train, X_test, config, y_train=y_train)
        assert "nonexistent_te" not in out_train.columns

    def test_no_nans_or_infs(self, comp, train_test):
        X_train, X_test, y_train = train_test
        config = {"target_encode": ["cat"]}
        out_train, out_test = comp.apply_feature_config(
            X_train, X_test, config, y_train=y_train)
        assert not out_train["cat_te"].isna().any()
        assert not np.isinf(out_train["cat_te"]).any()
        assert not out_test["cat_te"].isna().any()
        assert not np.isinf(out_test["cat_te"]).any()

    def test_te_smoothing_parameter(self, comp, train_test):
        X_train, X_test, y_train = train_test
        config_low = {"target_encode": ["cat"], "te_smoothing": 1}
        config_high = {"target_encode": ["cat"], "te_smoothing": 1000}
        out_low, _ = comp.apply_feature_config(
            X_train, X_test, config_low, y_train=y_train)
        out_high, _ = comp.apply_feature_config(
            X_train, X_test, config_high, y_train=y_train)
        # High smoothing should pull values closer to global mean
        global_mean = float(y_train.mean())
        low_var = float((out_low["cat_te"] - global_mean).abs().mean())
        high_var = float((out_high["cat_te"] - global_mean).abs().mean())
        assert high_var < low_var

    def test_singleton_category_guarded(self, comp):
        """Categories with count=1 should not cause division by zero."""
        X_train = pd.DataFrame({"cat": ["a", "b", "c", "d"]})
        X_test = pd.DataFrame({"cat": ["a"]})
        y_train = pd.Series([1.0, 2.0, 3.0, 4.0])
        config = {"target_encode": ["cat"]}
        out_train, out_test = comp.apply_feature_config(
            X_train, X_test, config, y_train=y_train)
        assert not out_train["cat_te"].isna().any()
        assert not np.isinf(out_train["cat_te"]).any()


# ---------------------------------------------------------------------------
# combine_train_test flag
# ---------------------------------------------------------------------------

class TestCombineTrainTest:
    def test_default_is_independent(self, comp, train_test):
        """Without the flag, transforms are applied independently."""
        X_train, X_test, _ = train_test
        config = {"log_transform": ["a"]}
        out_train, out_test = comp.apply_feature_config(X_train, X_test, config)
        # Pointwise: results should match applying to each independently
        expected_train = np.log1p(X_train["a"].clip(lower=0))
        expected_test = np.log1p(X_test["a"].clip(lower=0))
        np.testing.assert_allclose(out_train["a_log"], expected_train)
        np.testing.assert_allclose(out_test["a_log"], expected_test)

    def test_false_same_as_default(self, comp, train_test):
        """Explicit False produces same result as absent flag."""
        X_train, X_test, _ = train_test
        config_default = {"log_transform": ["a"], "interactions": [["a", "b"]]}
        config_false = {"log_transform": ["a"], "interactions": [["a", "b"]],
                        "combine_train_test": False}
        out_d_train, out_d_test = comp.apply_feature_config(
            X_train, X_test, config_default)
        out_f_train, out_f_test = comp.apply_feature_config(
            X_train, X_test, config_false)
        pd.testing.assert_frame_equal(out_d_train, out_f_train)
        pd.testing.assert_frame_equal(out_d_test, out_f_test)

    def test_true_uses_combined(self, comp, train_test):
        """combine_train_test=True concats before transform."""
        X_train, X_test, _ = train_test
        config = {"log_transform": ["a"], "combine_train_test": True}
        out_train, out_test = comp.apply_feature_config(X_train, X_test, config)
        # Still pointwise, so values are the same — but verify both present
        expected_train = np.log1p(X_train["a"].clip(lower=0))
        expected_test = np.log1p(X_test["a"].clip(lower=0))
        np.testing.assert_allclose(out_train["a_log"], expected_train)
        np.testing.assert_allclose(out_test["a_log"], expected_test)

    def test_true_interactions(self, comp, train_test):
        X_train, X_test, _ = train_test
        config = {"interactions": [["a", "b"]], "combine_train_test": True}
        out_train, out_test = comp.apply_feature_config(X_train, X_test, config)
        np.testing.assert_allclose(out_train["a_x_b"], X_train["a"] * X_train["b"])
        np.testing.assert_allclose(out_test["a_x_b"], X_test["a"] * X_test["b"])

    def test_true_aggregations(self, comp, train_test):
        X_train, X_test, _ = train_test
        config = {"aggregations": {"sum_ab": "a + b"}, "combine_train_test": True}
        out_train, out_test = comp.apply_feature_config(X_train, X_test, config)
        np.testing.assert_allclose(out_train["sum_ab"], X_train["a"] + X_train["b"])
        np.testing.assert_allclose(out_test["sum_ab"], X_test["a"] + X_test["b"])

    def test_true_polynomial(self, comp, train_test):
        X_train, X_test, _ = train_test
        config = {"polynomial": ["a"], "combine_train_test": True}
        out_train, out_test = comp.apply_feature_config(X_train, X_test, config)
        np.testing.assert_allclose(out_train["a_sq"], X_train["a"] ** 2)
        np.testing.assert_allclose(out_test["a_sq"], X_test["a"] ** 2)

    def test_true_drop_columns(self, comp, train_test):
        X_train, X_test, _ = train_test
        config = {"drop_columns": ["c"], "combine_train_test": True}
        out_train, out_test = comp.apply_feature_config(X_train, X_test, config)
        assert "c" not in out_train.columns
        assert "c" not in out_test.columns

    def test_false_drop_columns(self, comp, train_test):
        X_train, X_test, _ = train_test
        config = {"drop_columns": ["c"], "combine_train_test": False}
        out_train, out_test = comp.apply_feature_config(X_train, X_test, config)
        assert "c" not in out_train.columns
        assert "c" not in out_test.columns

    def test_target_encoding_uses_train_only_regardless(self, comp, train_test):
        """Target encoding must use train labels only, regardless of combine flag."""
        X_train, X_test, y_train = train_test
        config_sep = {"target_encode": ["cat"], "combine_train_test": False}
        config_comb = {"target_encode": ["cat"], "combine_train_test": True}
        out_sep_train, out_sep_test = comp.apply_feature_config(
            X_train, X_test, config_sep, y_train=y_train)
        out_comb_train, out_comb_test = comp.apply_feature_config(
            X_train, X_test, config_comb, y_train=y_train)
        # Target encoding is after the combine/split, so results should be identical
        np.testing.assert_allclose(out_sep_train["cat_te"], out_comb_train["cat_te"])
        np.testing.assert_allclose(out_sep_test["cat_te"], out_comb_test["cat_te"])

    def test_all_transforms_combined_flag(self, comp, train_test):
        """Full config with combine_train_test=True produces valid output."""
        X_train, X_test, y_train = train_test
        config = {
            "log_transform": ["a"],
            "interactions": [["a", "b"]],
            "polynomial": ["b"],
            "aggregations": {"sum_ab": "a + b"},
            "drop_columns": ["c"],
            "target_encode": ["cat"],
            "combine_train_test": True,
        }
        out_train, out_test = comp.apply_feature_config(
            X_train, X_test, config, y_train=y_train)
        assert "a_log" in out_train.columns
        assert "a_x_b" in out_train.columns
        assert "b_sq" in out_train.columns
        assert "sum_ab" in out_train.columns
        assert "cat_te" in out_train.columns
        assert "c" not in out_train.columns
        assert "a_log" in out_test.columns
        assert "c" not in out_test.columns


# ---------------------------------------------------------------------------
# Combined train+test consistency (legacy — now tests the combined path)
# ---------------------------------------------------------------------------

class TestCombinedConsistency:
    def test_log_transform_identical_for_same_value(self, comp):
        """Same value in train and test should produce same log transform."""
        X_train = pd.DataFrame({"a": [5.0, 10.0]})
        X_test = pd.DataFrame({"a": [5.0]})
        out_train, out_test = comp.apply_feature_config(
            X_train, X_test, {"log_transform": ["a"]})
        assert out_train["a_log"].iloc[0] == pytest.approx(out_test["a_log"].iloc[0])

    def test_aggregation_computed_independently(self, comp):
        """With default (no combine), aggregations applied to each independently."""
        X_train = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
        X_test = pd.DataFrame({"a": [5.0], "b": [6.0]})
        out_train, out_test = comp.apply_feature_config(
            X_train, X_test, {"aggregations": {"sum_ab": "a + b"}})
        assert out_test["sum_ab"].iloc[0] == pytest.approx(11.0)


# ---------------------------------------------------------------------------
# No DataFrame fragmentation warnings
# ---------------------------------------------------------------------------

class TestNoFragmentationWarning:
    def test_many_transforms_no_warning(self, comp):
        """Many column additions should not trigger PerformanceWarning."""
        import warnings
        cols = {f"c{i}": np.random.rand(50) for i in range(30)}
        X_train = pd.DataFrame(cols)
        X_test = pd.DataFrame({k: v[:10] for k, v in cols.items()})
        y_train = pd.Series(np.random.rand(50))
        num_cols = list(cols.keys())
        config = {
            "log_transform": num_cols[:10],
            "polynomial": num_cols[10:20],
            "interactions": [[num_cols[i], num_cols[i + 1]]
                             for i in range(20, 29)],
            "target_encode": [],  # no categoricals here
        }
        with warnings.catch_warnings():
            warnings.simplefilter("error", category=pd.errors.PerformanceWarning)
            out_train, out_test = comp.apply_feature_config(
                X_train, X_test, config, y_train=y_train)
        # Verify columns were actually created
        assert f"c0_log" in out_train.columns
        assert f"c10_sq" in out_train.columns
        assert f"c20_x_c21" in out_train.columns

    def test_many_target_encodes_no_warning(self, comp):
        """Many target-encoded columns should not trigger PerformanceWarning."""
        import warnings
        data = {f"cat{i}": np.random.choice(["a", "b", "c"], 50)
                for i in range(20)}
        data["num"] = np.random.rand(50)
        X_train = pd.DataFrame(data)
        X_test = pd.DataFrame({k: v[:10] for k, v in data.items()})
        y_train = pd.Series(np.random.rand(50))
        config = {
            "target_encode": [f"cat{i}" for i in range(20)],
        }
        with warnings.catch_warnings():
            warnings.simplefilter("error", category=pd.errors.PerformanceWarning)
            out_train, out_test = comp.apply_feature_config(
                X_train, X_test, config, y_train=y_train)
        assert "cat0_te" in out_train.columns
        assert "cat19_te" in out_train.columns


# ---------------------------------------------------------------------------
# New column cleanup (inf/nan → 0.0)
# ---------------------------------------------------------------------------

class TestNewColumnCleanup:
    def test_inf_replaced_with_zero(self, comp):
        X_train = pd.DataFrame({"a": [1.0, 0.0, 3.0], "b": [0.0, 0.0, 1.0]})
        X_test = pd.DataFrame({"a": [1.0], "b": [0.0]})
        config = {"aggregations": {"ratio": "a / b"}}
        out_train, _ = comp.apply_feature_config(X_train, X_test, config)
        assert not np.isinf(out_train["ratio"]).any()
        assert not out_train["ratio"].isna().any()

    def test_original_nans_preserved(self, comp):
        """Original columns should NOT have their NaNs cleaned."""
        X_train = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [10.0, 20.0, 30.0]})
        X_test = pd.DataFrame({"a": [np.nan], "b": [40.0]})
        config = {"log_transform": ["b"]}
        out_train, _ = comp.apply_feature_config(X_train, X_test, config)
        assert out_train["a"].isna().sum() == 1  # original NaN preserved


# ---------------------------------------------------------------------------
# apply_post_process
# ---------------------------------------------------------------------------

class TestPostProcess:
    def test_clip(self, comp):
        preds = np.array([-1.0, 0.5, 2.0])
        result = comp.apply_post_process(preds, {"post_process": {"clip": [0, 1]}})
        np.testing.assert_allclose(result, [0.0, 0.5, 1.0])

    def test_exp(self, comp):
        preds = np.array([0.0, 1.0])
        result = comp.apply_post_process(preds, {"post_process": {"exp": True}})
        np.testing.assert_allclose(result, np.expm1([0.0, 1.0]))

    def test_noop(self, comp):
        preds = np.array([1.0, 2.0, 3.0])
        result = comp.apply_post_process(preds, {})
        np.testing.assert_allclose(result, preds)

    def test_empty_post_process(self, comp):
        preds = np.array([1.0, 2.0])
        result = comp.apply_post_process(preds, {"post_process": {}})
        np.testing.assert_allclose(result, preds)

    def test_clip_and_exp_combined(self, comp):
        preds = np.array([-1.0, 5.0, 12.0])
        result = comp.apply_post_process(preds, {"post_process": {"clip": [0, 12], "exp": True}})
        clipped = np.clip(preds, 0, 12)
        expected = np.expm1(clipped)
        np.testing.assert_allclose(result, expected)


# ---------------------------------------------------------------------------
# prepare_features
# ---------------------------------------------------------------------------

class TestPrepareFeatures:
    def test_delegates_to_apply_feature_config(self, comp, train_test):
        X_train, X_test, y_train = train_test
        config = {"features": {"log_transform": ["a"]}}
        out_train, out_test = comp.prepare_features(
            X_train, config, X_test=X_test, y_train=y_train)
        assert "a_log" in out_train.columns
        assert "a_log" in out_test.columns

    def test_no_features_key_still_encodes_categoricals(self, comp, train_test):
        X_train, X_test, _ = train_test
        out_train, out_test = comp.prepare_features(X_train, {}, X_test=X_test)
        # Numeric columns unchanged
        for col in ["a", "b", "c"]:
            pd.testing.assert_series_equal(out_train[col], X_train[col])
        # Categorical column encoded to numeric
        assert pd.api.types.is_numeric_dtype(out_train["cat"])

    def test_creates_empty_X_test_when_none(self, comp, train_test):
        X_train, _, y_train = train_test
        config = {"features": {"log_transform": ["a"]}}
        out_train, out_test = comp.prepare_features(
            X_train, config, y_train=y_train)
        assert len(out_test) == 0
        assert "a_log" in out_test.columns


# ---------------------------------------------------------------------------
# Multiple transforms combined
# ---------------------------------------------------------------------------

class TestCombinedTransforms:
    def test_all_transforms_together(self, comp, train_test):
        X_train, X_test, y_train = train_test
        config = {
            "imputation": "median",
            "log_transform": ["a"],
            "interactions": [["a", "b"]],
            "polynomial": ["b"],
            "aggregations": {"sum_ab": "a + b"},
            "drop_columns": ["c"],
            "target_encode": ["cat"],
        }
        out_train, out_test = comp.apply_feature_config(
            X_train, X_test, config, y_train=y_train)
        assert "a_log" in out_train.columns
        assert "a_x_b" in out_train.columns
        assert "b_sq" in out_train.columns
        assert "sum_ab" in out_train.columns
        assert "cat_te" in out_train.columns
        assert "c" not in out_train.columns
        # Same for test
        assert "a_log" in out_test.columns
        assert "c" not in out_test.columns
