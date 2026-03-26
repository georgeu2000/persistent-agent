import os

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import OrdinalEncoder

from .base import CompetitionBase, register_competition

_CLASSIFIER_PARAM_REMOVALS = {'objective', 'eval_metric', 'metric', 'probability', 'loss'}

# Unified map: canonical class name -> regressor import path.
# Keys use "module.ClassName" for string-based registry entries and bare
# "ClassName" for type-based entries (matched via cls.__name__).
_REGRESSOR_MAP = {
    'LGBMClassifier': 'lightgbm.LGBMRegressor',
    'XGBClassifier': 'xgboost.XGBRegressor',
    'CatBoostClassifier': 'catboost.CatBoostRegressor',
    'RandomForestClassifier': 'sklearn.ensemble.RandomForestRegressor',
    'ExtraTreesClassifier': 'sklearn.ensemble.ExtraTreesRegressor',
    'GradientBoostingClassifier': 'sklearn.ensemble.GradientBoostingRegressor',
    'HistGradientBoostingClassifier': 'sklearn.ensemble.HistGradientBoostingRegressor',
    'MLPClassifier': 'sklearn.neural_network.MLPRegressor',
    'SGDClassifier': 'sklearn.linear_model.SGDRegressor',
    'RidgeClassifier': 'sklearn.linear_model.Ridge',
    'LogisticRegression': 'sklearn.linear_model.LinearRegression',
    'KNeighborsClassifier': 'sklearn.neighbors.KNeighborsRegressor',
    'SVC': 'sklearn.svm.SVR',
    'GaussianNB': 'sklearn.linear_model.Ridge',
    'LinearDiscriminantAnalysis': 'sklearn.linear_model.Ridge',
    'QuadraticDiscriminantAnalysis': 'sklearn.linear_model.Ridge',
}


class HousePricesCompetition(CompetitionBase):
    slug = "house-prices-advanced-regression-techniques"
    metric_name = "rmsle"
    higher_is_better = False

    def feature_space(self):
        return {
            "log_transform": [
                "LotFrontage", "LotArea", "MasVnrArea", "BsmtFinSF1", "BsmtFinSF2",
                "BsmtUnfSF", "TotalBsmtSF", "1stFlrSF", "2ndFlrSF", "GrLivArea",
                "GarageArea", "WoodDeckSF", "OpenPorchSF",
            ],
            "interactions": [
                ["OverallQual", "GrLivArea"],
                ["OverallQual", "TotalBsmtSF"],
                ["YearBuilt", "OverallQual"],
                ["GarageCars", "GarageArea"],
                ["TotalBsmtSF", "1stFlrSF"],
            ],
            "aggregations": {
                "TotalSF": "TotalBsmtSF + 1stFlrSF + 2ndFlrSF",
                "TotalBath": "FullBath + 0.5 * HalfBath + BsmtFullBath + 0.5 * BsmtHalfBath",
                "TotalPorchSF": "OpenPorchSF + EnclosedPorch + 3SsnPorch + ScreenPorch",
                "HouseAge": "YrSold - YearBuilt",
                "RemodAge": "YrSold - YearRemodAdd",
            },
            "polynomial": ["OverallQual", "GrLivArea", "TotalBsmtSF"],
            "drop_columns": [
                "Alley", "PoolQC", "MiscFeature", "Fence", "FireplaceQu",
                "Utilities", "Street", "Condition2", "RoofMatl", "Heating",
            ],
        }

    def apply_feature_config(self, X, feature_config):
        if not feature_config:
            return X
        X = X.copy()

        # Competition-specific aggregations
        def _col(d, name):
            return d[name] if name in d.columns else 0.0

        agg_formulas = {
            "TotalSF": lambda d: _col(d, "TotalBsmtSF") + _col(d, "1stFlrSF") + _col(d, "2ndFlrSF"),
            "TotalBath": lambda d: _col(d, "FullBath") + 0.5 * _col(d, "HalfBath") + _col(d, "BsmtFullBath") + 0.5 * _col(d, "BsmtHalfBath"),
            "TotalPorchSF": lambda d: _col(d, "OpenPorchSF") + _col(d, "EnclosedPorch") + _col(d, "3SsnPorch") + _col(d, "ScreenPorch"),
            "HouseAge": lambda d: _col(d, "YrSold") - _col(d, "YearBuilt"),
            "RemodAge": lambda d: _col(d, "YrSold") - _col(d, "YearRemodAdd"),
        }
        for name in feature_config.get("aggregations", []):
            if name in agg_formulas:
                X[name] = agg_formulas[name](X)

        # Delegate generic transforms to base
        return super().apply_feature_config(X, feature_config)

    def load_data(self):
        train_df = pd.read_csv(os.path.join(self.data_dir, "train.csv"))
        test_df = pd.read_csv(os.path.join(self.data_dir, "test.csv"))

        y_train = np.log1p(train_df["SalePrice"])

        drop_cols = ["Id", "SalePrice"]
        features = [c for c in train_df.columns if c not in drop_cols]

        cat_cols = [col for col in features if not pd.api.types.is_numeric_dtype(train_df[col])]
        if cat_cols:
            train_df[cat_cols] = train_df[cat_cols].fillna("__MISSING__")
            test_df[cat_cols] = test_df[cat_cols].fillna("__MISSING__")
            encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            train_df[cat_cols] = encoder.fit_transform(train_df[cat_cols])
            test_df[cat_cols] = encoder.transform(test_df[cat_cols])

        X_train = train_df[features]
        test_ids = test_df["Id"]
        X_test = test_df[features]

        return X_train, y_train, X_test, test_ids

    def adjust_model_entry(self, entry):
        entry = dict(entry)
        cls = entry['class']

        # Normalize to short class name for lookup
        if isinstance(cls, type):
            short_name = cls.__name__
        else:
            short_name = str(cls).rsplit('.', 1)[-1]

        if short_name in _REGRESSOR_MAP:
            entry['class'] = _REGRESSOR_MAP[short_name]

        # Remove classification-specific default params
        params = dict(entry['default_params'])
        for key in _CLASSIFIER_PARAM_REMOVALS:
            params.pop(key, None)
        entry['default_params'] = params
        entry['strip_config_keys'] = _CLASSIFIER_PARAM_REMOVALS

        return entry

    def score(self, y_true, y_pred):
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))

    def format_submission(self, test_ids, predictions):
        return pd.DataFrame({"Id": test_ids, "SalePrice": np.expm1(predictions)})


register_competition(HousePricesCompetition)
