from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier,
    GradientBoostingClassifier, HistGradientBoostingClassifier
)
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier
import lightgbm as lgb

MODEL_REGISTRY = {
    'lightgbm': {
        'class': lgb.LGBMClassifier,
        'default_params': {
            'objective': 'binary', 'metric': 'auc',
            'learning_rate': 0.05, 'num_leaves': 31,
            'n_estimators': 300, 'verbose': -1,
        },
        'needs_scaling': False,
    },
    'xgboost': {
        'class': 'xgboost.XGBClassifier',
        'default_params': {
            'objective': 'binary:logistic', 'eval_metric': 'auc',
            'learning_rate': 0.05, 'max_depth': 6,
            'n_estimators': 300, 'verbosity': 0,
        },
        'needs_scaling': False,
    },
    'catboost': {
        'class': 'catboost.CatBoostClassifier',
        'default_params': {
            'iterations': 300, 'learning_rate': 0.05,
            'depth': 6, 'verbose': 0,
        },
        'needs_scaling': False,
    },
    'random_forest': {
        'class': RandomForestClassifier,
        'default_params': {'n_estimators': 300, 'max_depth': 10, 'random_state': 42},
        'needs_scaling': False,
    },
    'extra_trees': {
        'class': ExtraTreesClassifier,
        'default_params': {'n_estimators': 300, 'max_depth': 10, 'random_state': 42},
        'needs_scaling': False,
    },
    'hist_gradient_boosting': {
        'class': HistGradientBoostingClassifier,
        'default_params': {'max_iter': 300, 'learning_rate': 0.05, 'max_depth': 6},
        'needs_scaling': False,
    },
    'gradient_boosting': {
        'class': GradientBoostingClassifier,
        'default_params': {'n_estimators': 200, 'learning_rate': 0.05, 'max_depth': 5},
        'needs_scaling': False,
    },
    'logistic_regression': {
        'class': LogisticRegression,
        'default_params': {'max_iter': 1000, 'C': 1.0, 'solver': 'lbfgs'},
        'needs_scaling': True,
    },
    'ridge': {
        'class': RidgeClassifier,
        'default_params': {'alpha': 1.0},
        'needs_scaling': True,
    },
    'sgd': {
        'class': SGDClassifier,
        'default_params': {'loss': 'modified_huber', 'max_iter': 1000, 'random_state': 42},
        'needs_scaling': True,
    },
    'knn': {
        'class': KNeighborsClassifier,
        'default_params': {'n_neighbors': 5},
        'needs_scaling': True,
    },
    'svm': {
        'class': SVC,
        'default_params': {'kernel': 'rbf', 'C': 1.0, 'probability': True},
        'needs_scaling': True,
    },
    'naive_bayes': {
        'class': GaussianNB,
        'default_params': {},
        'needs_scaling': True,
    },
    'lda': {
        'class': LinearDiscriminantAnalysis,
        'default_params': {},
        'needs_scaling': False,
    },
    'qda': {
        'class': QuadraticDiscriminantAnalysis,
        'default_params': {},
        'needs_scaling': False,
    },
    'mlp': {
        'class': MLPClassifier,
        'default_params': {
            'hidden_layer_sizes': (100,), 'max_iter': 500,
            'learning_rate_init': 0.001, 'random_state': 42,
        },
        'needs_scaling': True,
    },
    'tabnet': {
        'class': 'pytorch_tabnet.tab_model.TabNetClassifier',
        'default_params': {'verbose': 0, 'max_epochs': 100},
        'needs_scaling': False,
    },
}

SKIP_KEYS = {'model', 'n_folds', 'reasoning'}
