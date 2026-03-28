import pytest
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from solvers.solve import extract_feature_importances, format_feature_importances

class TestFeatureImportanceExtraction:
    def test_extract_from_tree_model(self):
        model = RandomForestRegressor(n_estimators=10, random_state=42)
        X = np.random.rand(100, 3)
        y = np.random.rand(100)
        model.fit(X, y)
        
        feature_names = ["feat_A", "feat_B", "feat_C"]
        importances = extract_feature_importances(model, feature_names)
        
        assert len(importances) == 3
        assert "feat_A" in importances
        assert all(isinstance(v, float) for v in importances.values())
        assert sum(importances.values()) > 0

    def test_extract_from_linear_model(self):
        model = Ridge(random_state=42)
        X = np.random.rand(100, 3)
        y = np.random.rand(100)
        model.fit(X, y)
        
        feature_names = ["feat_A", "feat_B", "feat_C"]
        importances = extract_feature_importances(model, feature_names)
        
        assert len(importances) == 3
        assert "feat_A" in importances
        assert all(v >= 0 for v in importances.values()) # Should be absolute values

    def test_extract_from_pipeline(self):
        estimator = Ridge(random_state=42)
        model = Pipeline([
            ('imputer', SimpleImputer()),
            ('model', estimator)
        ])
        X = np.random.rand(100, 3)
        y = np.random.rand(100)
        model.fit(X, y)
        
        feature_names = ["feat_A", "feat_B", "feat_C"]
        importances = extract_feature_importances(model, feature_names)
        
        assert len(importances) == 3
        assert "feat_A" in importances

    def test_extract_unsupported_model(self):
        class DummyModel:
            pass
        
        model = DummyModel()
        feature_names = ["feat_A", "feat_B"]
        importances = extract_feature_importances(model, feature_names)
        
        assert importances == {}

class TestFeatureImportanceFormatting:
    def test_format_empty_dict(self):
        result = format_feature_importances({})
        assert result == "Not available for this model type."

    def test_format_normalizes_and_sorts(self):
        # Create 15 features to test top 10 and bottom 10
        importances = {f"feat_{i}": float(i) for i in range(15)}
        
        result = format_feature_importances(importances)
        
        assert "Top:" in result
        assert "Bottom:" in result
        
        # feat_14 should be first in Top
        assert "feat_14" in result.split("|")[0]
        # feat_0 should be last in Bottom
        assert "feat_0" in result.split("|")[1]

    def test_format_handles_zero_sum(self):
        importances = {"feat_A": 0.0, "feat_B": 0.0}
        result = format_feature_importances(importances)
        
        assert "Top: feat_A, feat_B" in result or "Top: feat_B, feat_A" in result
