import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

# ==========================================================
# DATASET (PROVIDED)
# ==========================================================

def load_fraud_data():
    """
    Generates a synthetic dataset for fraud detection.
    """
    np.random.seed(42)

    normal = np.random.multivariate_normal(
        mean=[50, 30],
        cov=[[100, 20],[20, 50]],
        size=300
    )

    fraud = np.random.uniform(
        low=[0, 0],
        high=[120, 100],
        size=(40,2)
    )

    X = np.vstack([normal, fraud])

    y = np.ones(len(X))
    y[-40:] = -1

    return X, y

# ==========================================================
# ISOLATION FOREST
# ==========================================================

def fit_isolation_forest(X):
    """
    Trains an Isolation Forest model on the given dataset.
    """
    # Assuming roughly 40/340 ~ 0.12 contamination rate based on the dataset
    model = IsolationForest(contamination=0.12, random_state=42)
    model.fit(X)
    return model

def predict_iforest(model, X):
    """
    Predicts whether each data point is normal or anomalous.
    """
    return model.predict(X)

def compute_iforest_scores(model, X):
    """
    Computes anomaly scores for each data point.
    """
    # Note: scikit-learn's decision_function returns positive values for normal points 
    # and negative values for anomalies. Lower = more anomalous.
    return model.decision_function(X)

# ==========================================================
# GAUSSIAN (FROM SCRATCH)
# ==========================================================

def compute_gaussian_params(X):
    """
    Estimates the parameters of a multivariate Gaussian distribution.
    """
    mu = np.mean(X, axis=0)
    # np.cov expects variables as rows by default, so we transpose X or set rowvar=False
    sigma = np.cov(X, rowvar=False) 
    return mu, sigma

def gaussian_density(X, mu, sigma):
    """
    Computes the probability density of each data point under
    a multivariate Gaussian distribution.
    """
    d = X.shape[1]
    cov_inv = np.linalg.inv(sigma)
    cov_det = np.linalg.det(sigma)
    
    # (X - mu)
    diff = X - mu
    
    # Vectorized computation of exponent: -0.5 * (X-mu)^T * Sigma^-1 * (X-mu)
    # diff.dot(cov_inv) gives shape (N, d). Multiplying element-wise by diff and summing 
    # along axis 1 gives the quadratic form for each data point.
    exponent = -0.5 * np.sum(diff.dot(cov_inv) * diff, axis=1)
    
    coefficient = 1.0 / np.sqrt(((2 * np.pi) ** d) * cov_det)
    densities = coefficient * np.exp(exponent)
    
    return densities

def predict_gaussian(X, mu, sigma, threshold):
    """
    Classifies data points as normal or anomalous based on
    their probability density.
    """
    densities = gaussian_density(X, mu, sigma)
    predictions = np.ones(len(X))
    predictions[densities < threshold] = -1
    return predictions

# ==========================================================
# VISUALIZATION
# ==========================================================

def plot_points(X, labels, title):
    """
    Plots the dataset in a 2D feature space.
    """
    # Scatter plot with a colormap to distinguish 1 (Normal) and -1 (Anomaly)
    plt.scatter(X[:,0], X[:,1], c=labels, cmap=plt.cm.coolwarm, edgecolors='k')
    plt.title(title)

def plot_decision_boundary(model_or_fn, X, method):
    """
    Visualizes the decision regions of the anomaly detection method.
    """
    # Create a mesh grid covering the data bounds
    x_min, x_max = X[:, 0].min() - 10, X[:, 0].max() + 10
    y_min, y_max = X[:, 1].min() - 10, X[:, 1].max() + 10
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100), 
                         np.linspace(y_min, y_max, 100))
    grid = np.c_[xx.ravel(), yy.ravel()]

    if method == "iforest":
        Z = model_or_fn.predict(grid)
    elif method == "gaussian":
        Z = model_or_fn(grid)
        
    Z = Z.reshape(xx.shape)
    
    # Plot contour and background
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)


# Main block to execute when script is run directly
if __name__ == "__main__":
    # 1. Load Data
    X, y_true = load_fraud_data()

    # 2. Fit and Predict with Isolation Forest
    if_model = fit_isolation_forest(X)
    if_preds = predict_iforest(if_model, X)

    # 3. Fit and Predict with Gaussian Density
    mu, sigma = compute_gaussian_params(X)
    densities = gaussian_density(X, mu, sigma)
    # Automatically pick a threshold (epsilon) that captures the lowest ~12% of densities (matching 40/340 fraud ratio)
    epsilon = np.percentile(densities, 12) 
    gauss_preds = predict_gaussian(X, mu, sigma, epsilon)

    # 4. Visualizations
    plt.figure(figsize=(18, 5))

    plt.subplot(1, 3, 1)
    plot_points(X, y_true, "True Data Distribution\n(Red=Fraud, Blue=Normal)")

    plt.subplot(1, 3, 2)
    plot_decision_boundary(if_model, X, "iforest")
    plot_points(X, if_preds, "Isolation Forest Boundaries")

    plt.subplot(1, 3, 3)
    # Wrap the gaussian prediction in a lambda function so the boundary plotter can easily call it
    gauss_fn = lambda x: predict_gaussian(x, mu, sigma, threshold=epsilon)
    plot_decision_boundary(gauss_fn, X, "gaussian")
    plot_points(X, gauss_preds, f"Gaussian Density Boundaries\n(Threshold={epsilon:.1e})")

    plt.tight_layout()
    plt.show()