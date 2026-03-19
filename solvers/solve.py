import sys
import json
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder
import numpy as np

def solve(config):
    train = pd.read_csv('data/predict_customer_churn/train.csv')

    # target: map Yes/No to 1/0
    train['Churn'] = train['Churn'].map({'Yes': 1, 'No': 0})

    # TotalCharges has some blank strings — coerce to numeric
    train['TotalCharges'] = pd.to_numeric(train['TotalCharges'], errors='coerce')
    train['TotalCharges'] = train['TotalCharges'].fillna(0.0)

    # drop id column
    drop_cols = ['id', 'Churn']
    features = [c for c in train.columns if c not in drop_cols]

    # label-encode categorical string columns
    label_encoders = {}
    for col in features:
        if train[col].dtype == 'object':
            le = LabelEncoder()
            train[col] = le.fit_transform(train[col].astype(str))
            label_encoders[col] = le

    X = train[features]
    y = train['Churn']

    params = {
        'objective': 'binary',
        'metric': 'auc',
        'learning_rate': config.get('learning_rate', 0.05),
        'num_leaves': config.get('num_leaves', 31),
        'n_estimators': config.get('n_estimators', 300),
        'verbose': -1
    }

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

if __name__ == '__main__':
    config = json.loads(sys.argv[1])
    result = solve(config)
    print(json.dumps(result))
