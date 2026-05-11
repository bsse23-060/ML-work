"""
Lab 10 Solution
Model Optimization & Feature Engineering
"""

import numpy as np
import pandas as pd

from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score, KFold
from sklearn.tree import DecisionTreeClassifier


# =========================
# INTERNAL HELPER
# =========================
def _prepare_features(X):
    """
    Converts categorical columns to numeric using one-hot encoding.
    Works for pandas DataFrame input and leaves numpy arrays unchanged.
    """
    if isinstance(X, pd.DataFrame):
        X_prepared = X.copy()
        cat_cols = X_prepared.select_dtypes(include=["object", "category"]).columns
        if len(cat_cols) > 0:
            X_prepared = pd.get_dummies(X_prepared, columns=list(cat_cols), drop_first=False)
        return X_prepared
    return X


# =========================
# LOAD DATA
# =========================
def load_data(path="lab10_data.csv"):
    df = pd.read_csv(path)
    X = df.drop(columns=["target"])
    y = df["target"]
    return X, y


# =========================
# PART A: GRID SEARCH
# =========================
def run_grid_search(X, y):
    """
    - Defines param_grid
    - Uses GridSearchCV
    - Returns best estimator
    """
    X_prepared = _prepare_features(X)

    param_grid = {
        "max_depth": [2, 3, 4, 5, None],
        "min_samples_split": [2, 5, 10, 20],
    }

    grid = GridSearchCV(
        estimator=DecisionTreeClassifier(random_state=42),
        param_grid=param_grid,
        cv=5,
        scoring="accuracy",
    )
    grid.fit(X_prepared, y)
    return grid.best_estimator_


# =========================
# PART A: RANDOM SEARCH
# =========================
def run_random_search(X, y):
    """
    - Defines param_dist
    - Uses RandomizedSearchCV
    - Returns best estimator
    """
    X_prepared = _prepare_features(X)

    param_dist = {
        "max_depth": [2, 3, 4, 5, 6, 7, 8, 9, 10, None],
        "min_samples_split": list(range(2, 31)),
    }

    random_search = RandomizedSearchCV(
        estimator=DecisionTreeClassifier(random_state=42),
        param_distributions=param_dist,
        n_iter=10,
        cv=5,
        scoring="accuracy",
        random_state=42,
    )
    random_search.fit(X_prepared, y)
    return random_search.best_estimator_


# =========================
# PART A: OPTUNA
# =========================
def run_optuna(X, y):
    """
    - Defines objective
    - Runs study.optimize
    - Returns best params
    """
    try:
        import optuna
    except ImportError as exc:
        raise ImportError(
            "Optuna is not installed. Install it first using: pip install optuna"
        ) from exc

    X_prepared = _prepare_features(X)

    def objective(trial):
        max_depth = trial.suggest_int("max_depth", 2, 10)
        min_samples_split = trial.suggest_int("min_samples_split", 2, 30)

        model = DecisionTreeClassifier(
            random_state=42,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
        )

        scores = cross_val_score(model, X_prepared, y, cv=5, scoring="accuracy")
        return scores.mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=20)
    return study.best_params


# =========================
# PART B: CROSS VALIDATION
# =========================
def evaluate_cv(model, X, y):
    """
    Returns:
        mean_accuracy, std_accuracy
    """
    X_prepared = _prepare_features(X)
    scores = cross_val_score(model, X_prepared, y, cv=5, scoring="accuracy")
    return float(scores.mean()), float(scores.std())


# =========================
# PART C: TARGET ENCODING
# =========================
def target_encode(df, column, target):
    """
    Naive target encoding (leakage-prone)
    """
    global_mean = df[target].mean()
    means = df.groupby(column)[target].mean()
    encoded = df[column].map(means)
    encoded = encoded.fillna(global_mean)
    return encoded


def kfold_target_encode(df, column, target, n_splits=5):
    """
    Leakage-safe encoding using out-of-fold means.
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    global_mean = df[target].mean()
    encoded = pd.Series(index=df.index, dtype=float)

    for train_idx, val_idx in kf.split(df):
        train_df = df.iloc[train_idx]
        val_df = df.iloc[val_idx]

        means = train_df.groupby(column)[target].mean()
        encoded.iloc[val_idx] = val_df[column].map(means).fillna(global_mean)

    return encoded


# =========================
# PART E: CYCLICAL FEATURES
# =========================
def encode_cyclical(feature, max_val):
    """
    Returns:
        sin_feature, cos_feature
    """
    feature = np.asarray(feature)
    sin_feature = np.sin(2 * np.pi * feature / max_val)
    cos_feature = np.cos(2 * np.pi * feature / max_val)
    return sin_feature, cos_feature