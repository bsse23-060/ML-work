"""
Lab 6 Starter Code
Decision Tree Split using Gini and Information Gain
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


# ============================================================
# DATASET
# ============================================================

def load_binary_iris():
    """
    Load iris dataset but keep only two classes.

    This simplifies the task to binary classification
    so that Gini impurity is easier to compute.

    Returns
    -------
    X_train, X_test, y_train, y_test
    """

    data = load_iris()

    X = data.data
    y = data.target

    mask = y < 2
    X = X[mask]
    y = y[mask]

    return train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )


# ============================================================
# STUDENT TASKS
# ============================================================

def gini(y):
    """
    Compute Gini impurity.

    Parameters
    ----------
    y : array-like

    Returns
    -------
    float
    """

    y = np.array(y)

    if len(y) == 0:
        return 0.0

    _, counts = np.unique(y, return_counts=True)
    probabilities = counts / len(y)

    return 1 - np.sum(probabilities ** 2)


def information_gain(parent, left, right):
    """
    Compute Information Gain.

    Parameters
    ----------
    parent : labels before split
    left : labels in left child
    right : labels in right child

    Returns
    -------
    float
    """

    parent = np.array(parent)
    left = np.array(left)
    right = np.array(right)

    n = len(parent)

    if len(left) == 0 or len(right) == 0:
        return 0.0

    parent_gini = gini(parent)
    left_gini = gini(left)
    right_gini = gini(right)

    weighted_children = (len(left) / n) * left_gini + (len(right) / n) * right_gini

    return parent_gini - weighted_children


def find_best_split(X, y):
    """
    Implement decision tree split search.

    Steps
    -----
    1. Loop over features
    2. Generate candidate thresholds
    3. Split dataset
    4. Compute information gain
    5. Track best split

    Returns
    -------
    best_feature
    best_threshold
    best_gain
    """

    best_feature = None
    best_threshold = None
    best_gain = -1

    n_features = X.shape[1]

    for feature in range(n_features):
        thresholds = candidate_thresholds(X[:, feature])

        for threshold in thresholds:
            _, _, y_left, y_right = split_dataset(X, y, feature, threshold)

            if len(y_left) == 0 or len(y_right) == 0:
                continue

            gain = information_gain(y, y_left, y_right)

            if gain > best_gain:
                best_gain = gain
                best_feature = feature
                best_threshold = threshold

    return best_feature, best_threshold, best_gain


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def split_dataset(X, y, feature, threshold):
    """
    Split dataset into left and right partitions.

    All samples with feature value <= threshold
    go to the left node.

    Returns
    -------
    X_left, X_right, y_left, y_right
    """

    mask = X[:, feature] <= threshold

    return X[mask], X[~mask], y[mask], y[~mask]


def candidate_thresholds(values):
    """
    Compute candidate thresholds for a feature.

    Thresholds are chosen as midpoints between
    consecutive sorted unique values.

    This mirrors the approach used in most
    decision tree implementations.
    """

    values = np.sort(np.unique(values))

    return (values[:-1] + values[1:]) / 2


def add_high_cardinality_feature(X):
    """
    Add deterministic high-cardinality feature.

    Each sample receives a unique value derived
    from its index.

    This allows us to observe the bias of
    decision trees toward features with many
    unique values.
    """

    N = len(X)

    index_feature = (np.arange(N) / N).reshape(-1, 1)

    return np.hstack([X, index_feature])


# ============================================================
# EXPERIMENT
# ============================================================

def run_split_experiment(X, y):

    feature, threshold, gain = find_best_split(X, y)

    print("Best Feature:", feature)
    print("Threshold:", threshold)
    print("Information Gain:", gain)


# ============================================================
# MAIN
# ============================================================

def main():

    X_train, X_test, y_train, y_test = load_binary_iris()

    print("Original Dataset")
    run_split_experiment(X_train, y_train)

    print("\nWith High Cardinality Feature")
    X_aug = add_high_cardinality_feature(X_train)
    run_split_experiment(X_aug, y_train)


if __name__ == "__main__":
    main()