import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OrdinalEncoder

from .base import CompetitionBase, register_competition


class CustomerChurnCompetition(CompetitionBase):
    slug = "playground-series-s6e3"
    metric_name = "roc_auc"
    higher_is_better = True

    def feature_space(self):
        return {
            "log_transform": ["tenure", "MonthlyCharges", "TotalCharges"],
            "interactions": [
                ["tenure", "MonthlyCharges"],
                ["tenure", "TotalCharges"],
                ["MonthlyCharges", "TotalCharges"],
            ],
            "aggregations": {
                "AvgMonthlyCharge": "TotalCharges / (tenure + 1)",
                "ChargeIncrease": "MonthlyCharges - TotalCharges / (tenure + 1)",
            },
            "polynomial": ["tenure", "MonthlyCharges"],
            "drop_columns": ["gender", "PhoneService"],
        }

    def apply_feature_config(self, X, feature_config):
        if not feature_config:
            return X
        X = X.copy()

        def _col(d, name):
            return d[name] if name in d.columns else 0.0

        agg_formulas = {
            "AvgMonthlyCharge": lambda d: _col(d, "TotalCharges") / (_col(d, "tenure") + 1),
            "ChargeIncrease": lambda d: _col(d, "MonthlyCharges") - _col(d, "TotalCharges") / (_col(d, "tenure") + 1),
        }
        for name in feature_config.get("aggregations", []):
            if name in agg_formulas:
                X[name] = agg_formulas[name](X)

        return super().apply_feature_config(X, feature_config)

    def load_data(self):
        train_df = pd.read_csv(os.path.join(self.data_dir, "train.csv"))
        test_df = pd.read_csv(os.path.join(self.data_dir, "test.csv"))

        train_df = self._fix_total_charges(train_df)
        test_df = self._fix_total_charges(test_df)

        y_train = train_df["Churn"].map({"Yes": 1, "No": 0})

        drop_cols = ["id", "Churn"]
        features = [c for c in train_df.columns if c not in drop_cols]

        cat_cols = [col for col in features if not pd.api.types.is_numeric_dtype(train_df[col])]
        if cat_cols:
            encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            train_df[cat_cols] = encoder.fit_transform(train_df[cat_cols].astype(str))
            test_df[cat_cols] = encoder.transform(test_df[cat_cols].astype(str))

        X_train = train_df[features]
        test_ids = test_df["id"]
        X_test = test_df[features]

        return X_train, y_train, X_test, test_ids

    def predict(self, model, X):
        if hasattr(model, "predict_proba"):
            return model.predict_proba(X)[:, 1]
        elif hasattr(model, "decision_function"):
            from scipy.special import expit
            return expit(model.decision_function(X))
        raise ValueError(f"{type(model).__name__} has no predict_proba or decision_function")

    def score(self, y_true, y_pred):
        return float(roc_auc_score(y_true, y_pred))

    def format_submission(self, test_ids, predictions):
        return pd.DataFrame({"id": test_ids, "Churn": predictions})

    def get_cv_splitter(self, config):
        n_folds = config.get("n_folds", 3)
        return StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

    @staticmethod
    def _fix_total_charges(df):
        df = df.copy()
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
        return df


register_competition(CustomerChurnCompetition)
