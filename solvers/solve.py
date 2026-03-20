import sys
import json
import os
import importlib
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
try:
    from solvers.models import MODEL_REGISTRY, SKIP_KEYS
except ModuleNotFoundError:
    from models import MODEL_REGISTRY, SKIP_KEYS

DATA_DIR = 'data/predict-customer-churn'


def _resolve_class(cls_or_str):
    if isinstance(cls_or_str, str):
        module_path, cls_name = cls_or_str.rsplit('.', 1)
        mod = importlib.import_module(module_path)
        return getattr(mod, cls_name)
    return cls_or_str


def build_model(config):
    model_name = config.get('model', 'lightgbm')
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model_name}'. Available: {', '.join(sorted(MODEL_REGISTRY))}")
    entry = MODEL_REGISTRY[model_name]
    cls = _resolve_class(entry['class'])

    params = dict(entry['default_params'])
    for k, v in config.items():
        if k not in SKIP_KEYS:
            params[k] = v

    # JSON lists -> tuples for params that expect tuples
    if 'hidden_layer_sizes' in params and isinstance(params['hidden_layer_sizes'], list):
        params['hidden_layer_sizes'] = tuple(params['hidden_layer_sizes'])

    estimator = cls(**params)

    if entry['needs_scaling']:
        model = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('model', estimator),
        ])
    else:
        model = estimator

    return model


def get_probabilities(model, X):
    if hasattr(model, 'predict_proba'):
        return model.predict_proba(X)[:, 1]
    elif hasattr(model, 'decision_function'):
        from scipy.special import expit
        return expit(model.decision_function(X))
    else:
        raise ValueError(f"Model {type(model).__name__} has no predict_proba or decision_function")


def preprocess(df, label_encoders=None):
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(0.0)

    drop_cols = ['id', 'Churn']
    features = [c for c in df.columns if c not in drop_cols]

    fit_encoders = label_encoders is None
    if fit_encoders:
        label_encoders = {}

    for col in features:
        if not pd.api.types.is_numeric_dtype(df[col]):
            if fit_encoders:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                label_encoders[col] = le
            else:
                le = label_encoders[col]
                df[col] = le.transform(df[col].astype(str))

    return df, features, label_encoders


def train(config):
    train_df = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'))
    train_df['Churn'] = train_df['Churn'].map({'Yes': 1, 'No': 0})
    train_df, features, _ = preprocess(train_df)

    X = train_df[features]
    y = train_df['Churn']

    kf = StratifiedKFold(n_splits=config.get('n_folds', 5), shuffle=True, random_state=42)
    scores = []

    for train_idx, val_idx in kf.split(X, y):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model = build_model(config)
        model.fit(X_train, y_train)
        preds = get_probabilities(model, X_val)
        scores.append(roc_auc_score(y_val, preds))

    return {'cv_score': float(np.mean(scores)), 'std': float(np.std(scores))}


def submit(config, experiment_id):
    train_df = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'))
    train_df['Churn'] = train_df['Churn'].map({'Yes': 1, 'No': 0})
    train_df, features, label_encoders = preprocess(train_df)

    test_df = pd.read_csv(os.path.join(DATA_DIR, 'test.csv'))
    test_ids = test_df['id']
    test_df, _, _ = preprocess(test_df, label_encoders=label_encoders)

    X_train = train_df[features]
    y_train = train_df['Churn']
    X_test = test_df[features]

    model = build_model(config)
    model.fit(X_train, y_train)
    preds = get_probabilities(model, X_test)

    submission = pd.DataFrame({'id': test_ids, 'Churn': preds})
    submissions_dir = os.path.join(DATA_DIR, 'submissions')
    os.makedirs(submissions_dir, exist_ok=True)
    filename = os.path.join(submissions_dir, f"submission_{experiment_id}.csv")
    submission.to_csv(filename, index=False)

    return {'submission_file': filename}


if __name__ == '__main__':
    mode = sys.argv[1]
    config = json.loads(sys.argv[2])

    if mode == 'train':
        result = train(config)
    elif mode == 'submit':
        experiment_id = sys.argv[3]
        result = submit(config, experiment_id)
    else:
        result = {'error': f'Unknown mode: {mode}'}

    print(json.dumps(result))
