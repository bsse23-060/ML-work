import numpy as np
import matplotlib.pyplot as plt

# ================================
# DATA GENERATION
# ================================

def generate_dataset(n=10, noise_std=0.1, seed=42):
    """
    Creates a small noisy dataset from y = sin(2πx) + ε.
    Returns:
      x: (n, 1)
      y: (n, 1)
    """
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, n)
    noise = rng.normal(loc=0.0, scale=noise_std, size=n)
    y = np.sin(2.0 * np.pi * x) + noise
    return x.reshape(-1, 1), y.reshape(-1, 1)

# ================================
# FEATURE ENGINEERING
# ================================

def build_polynomial_features(x, degree):
    """
    Builds polynomial features with an explicit bias column.

    For input x (N, 1), returns design matrix X (N, degree+1):
      [1, x, x^2, ..., x^degree]

    Notes:
    - Uses vectorized power computation instead of repeated hstack.
    """
    x = np.asarray(x).reshape(-1, 1)          # ensure (N, 1)
    powers = np.arange(degree + 1).reshape(1, -1)  # (1, D+1)
    # Broadcasting: (N, 1) ** (1, D+1) -> (N, D+1)
    X = x ** powers
    # x**0 is already 1, so column 0 is the bias term.
    return X

# ================================
# NORMAL EQUATION
# ================================

def normal_equation(X, y):
    """
    Ordinary Least Squares via the normal equation:
      w = (X^T X)^(-1) X^T y

    Returns:
      w: (D, 1)
    """
    X = np.asarray(X)
    y = np.asarray(y)
    XtX = X.T @ X
    Xty = X.T @ y
    w = np.linalg.inv(XtX) @ Xty
    return w

# ================================
# RIDGE REGRESSION
# ================================

def ridge_regression(X, y, lambda_):
    """
    Ridge regression closed-form:
      w = (X^T X + λI)^(-1) X^T y

    Important:
      - Bias (intercept) is NOT regularized, so I[0,0] = 0.
    """
    X = np.asarray(X)
    y = np.asarray(y)

    d = X.shape[1]
    reg = np.eye(d)
    reg[0, 0] = 0.0  # exclude bias from penalty

    A = (X.T @ X) + (lambda_ * reg)
    b = (X.T @ y)
    w = np.linalg.inv(A) @ b
    return w

# ================================
# ANALYSIS UTILITIES
# ================================

def compute_condition_number(X):
    return np.linalg.cond(X.T @ X)

def plot_results(x_train, y_train, x_plot, y_plot, title="Model Fit"):
    plt.scatter(x_train, y_train)
    plt.plot(x_plot, y_plot)
    plt.title(title)
    plt.show()

# ================================
# UNIT TESTS
# ================================

def test_polynomial_shape():
    x, _ = generate_dataset()
    X = build_polynomial_features(x, 20)
    assert X.shape[1] == 21, "Feature matrix should include bias + 20 degrees"

def test_normal_equation_solution():
    x, y = generate_dataset()
    X = build_polynomial_features(x, 2)
    w = normal_equation(X, y)
    assert w.shape[0] == X.shape[1], "Weight dimension mismatch"

def test_ridge_reduces_norm():
    x, y = generate_dataset()
    X = build_polynomial_features(x, 20)
    w_no_reg = normal_equation(X, y)
    w_reg = ridge_regression(X, y, 1.0)
    assert np.linalg.norm(w_reg) < np.linalg.norm(w_no_reg), \
        "Ridge should reduce coefficient magnitude"

def run_all_tests():
    test_polynomial_shape()
    test_normal_equation_solution()
    test_ridge_reduces_norm()
    print("All tests passed.")

if __name__ == "__main__":
    run_all_tests()