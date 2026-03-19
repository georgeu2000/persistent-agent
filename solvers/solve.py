import sys
import json
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
import numpy as np

def solve(config):
    train = pd.read_csv('data/titanic/train.csv')

    # basic preprocessing
    train['Sex'] = train['Sex'].map({'male': 0, 'female': 1})
    train['Age'] = train['Age'].fillna(train['Age'].median())
    train['Embarked'] = train['Embarked'].fillna('S').map({'S': 0, 'C': 1, 'Q': 2})

    features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
    X = train[features]
    y = train['Survived']

    params = {
        'objective': 'binary',
        'learning_rate': config.get('learning_rate', 0.1),
        'num_leaves': config.get('num_leaves', 31),
        'n_estimators': config.get('n_estimators', 100),
        'verbose': -1
    }

    kf = StratifiedKFold(n_splits=config.get('n_folds', 5), shuffle=True, random_state=42)
    scores = []

    for train_idx, val_idx in kf.split(X, y):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model = lgb.LGBMClassifier(**params)
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        scores.append(accuracy_score(y_val, preds))

    return {'cv_score': float(np.mean(scores)), 'std': float(np.std(scores))}

if __name__ == '__main__':
    config = json.loads(sys.argv[1])
    result = solve(config)
    print(json.dumps(result))
