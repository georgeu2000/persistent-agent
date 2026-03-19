import sys
import json
import os
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder
import numpy as np

DATA_DIR = 'data/predict_customer_churn'

def preprocess(df, label_encoders=None):
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(0.0)

    drop_cols = ['id', 'Churn']
    features = [c for c in df.columns if c not in drop_cols]

    fit_encoders = label_encoders is None
    if fit_encoders:
        label_encoders = {}

    for col in features:
        if df[col].dtype == 'object':
            if fit_encoders:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                label_encoders[col] = le
            else:
                le = label_encoders[col]
                df[col] = le.transform(df[col].astype(str))

    return df, features, label_encoders

def build_params(config):
    return {
        'objective': 'binary',
        'metric': 'auc',
        'learning_rate': config.get('learning_rate', 0.05),
        'num_leaves': config.get('num_leaves', 31),
        'n_estimators': config.get('n_estimators', 300),
        'verbose': -1
    }

def train(config):
    train_df = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'))
    train_df['Churn'] = train_df['Churn'].map({'Yes': 1, 'No': 0})
    train_df, features, _ = preprocess(train_df)

    X = train_df[features]
    y = train_df['Churn']
    params = build_params(config)

    kf = StratifiedKFold(n_splits=config.get('n_folds', 5), shuffle=True, random_state=42)
    scores = []

    for train_idx, val_idx in kf.split(X, y):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model = lgb.LGBMClassifier(**params)
        model.fit(X_train, y_train)
        preds = model.predict_proba(X_val)[:, 1]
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

    params = build_params(config)
    model = lgb.LGBMClassifier(**params)
    model.fit(X_train, y_train)
    preds = model.predict_proba(X_test)[:, 1]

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
