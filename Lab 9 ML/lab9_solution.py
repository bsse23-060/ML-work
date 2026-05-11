import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTEENN


# ==========================================================
# DATASETS (PROVIDED - DO NOT MODIFY)
# ==========================================================

def load_dataset_60_40():
    np.random.seed(42)

    normal = np.random.multivariate_normal(
        mean=[50, 50],
        cov=[[200, 80], [80, 200]],
        size=600
    )

    fraud = np.random.multivariate_normal(
        mean=[55, 55],  # VERY close mean
        cov=[[200, 80], [80, 200]],
        size=400
    )

    X = np.vstack([normal, fraud])
    y = np.array([0] * 600 + [1] * 400)

    return X, y


def load_dataset_90_10():
    np.random.seed(42)

    normal = np.random.multivariate_normal(
        mean=[50, 50],
        cov=[[300, 120], [120, 300]],
        size=900
    )

    fraud = np.random.multivariate_normal(
        mean=[51, 51],
        cov=[[300, 120], [120, 300]],
        size=100
    )

    X = np.vstack([normal, fraud])
    y = np.array([0] * 900 + [1] * 100)

    return X, y


# ==========================================================
# CORE TASKS
# ==========================================================

def train_logistic(X, y):
    """
    Train logistic regression using cross-entropy loss.
    """
    model = LogisticRegression(max_iter=1000, random_state=None)
    model.fit(X, y)
    return model


def evaluate_model(model, X, y):
    """
    Return accuracy and F1-score.
    """
    y_pred = model.predict(X)
    acc = accuracy_score(y, y_pred)
    f1 = f1_score(y, y_pred)
    return acc, f1


def apply_smote(X, y):
    """
    Apply SMOTE.
    """
    smote = SMOTE(random_state=None)
    X_resampled, y_resampled = smote.fit_resample(X, y)
    return X_resampled, y_resampled


def apply_smoteenn(X, y):
    """
    Apply SMOTEENN.
    """
    smoteenn = SMOTEENN(random_state=None)
    X_resampled, y_resampled = smoteenn.fit_resample(X, y)
    return X_resampled, y_resampled


def train_weighted_logistic(X, y):
    """
    Train logistic regression with class weights.
    """
    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=None
    )
    model.fit(X, y)
    return model