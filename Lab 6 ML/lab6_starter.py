import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, make_blobs

# ============================================================
# DATASET LOADERS
# ============================================================

def load_iris_dataset():
    """
    Load the Iris dataset using only two features:
    - Sepal Length (column 0)
    - Petal Length (column 2)

    Returns:
    - X: NumPy array of shape (150, 2)
    """
    data = load_iris()
    X = data.data[:, [0, 2]]
    return X


def generate_blobs(separable=True):
    """
    Generate synthetic cluster data.

    Parameters:
    - separable: if True, generate well-separated blobs
                 if False, generate overlapping blobs

    Returns:
    - X: NumPy array of shape (n_samples, 2)
    """
    if separable:
        X, _ = make_blobs(
            n_samples=300,
            centers=3,
            n_features=2,
            cluster_std=0.60,
            random_state=42
        )
    else:
        X, _ = make_blobs(
            n_samples=300,
            centers=3,
            n_features=2,
            cluster_std=1.80,
            random_state=42
        )
    return X


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def centroid_shift(old_centroids, new_centroids):
    """
    Compute L2 norm of centroid movement.
    """
    return np.linalg.norm(old_centroids - new_centroids)


# ============================================================
# KMEANS CLASS
# ============================================================

class MyKMeans:
    """
    K-Means clustering from scratch.
    Supports Euclidean, Manhattan, and Cosine distance.
    """

    def __init__(self, k=3, metric="euclidean", max_iter=100, tol=1e-4, random_state=42):
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError("k must be a positive integer.")
        if not isinstance(metric, str) or metric.lower() not in {"euclidean", "manhattan", "cosine"}:
            raise ValueError("Unsupported metric.")
        if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
            raise ValueError("max_iter must be a positive integer.")
        if not np.isfinite(tol) or tol < 0:
            raise ValueError("tol must be finite and nonnegative.")
        self.k = k
        self.metric = metric.lower()
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.centroids = None
        self.labels_ = None

    # --------------------------------------------------------
    # DISTANCE FUNCTION
    # --------------------------------------------------------

    def _distance(self, x1, x2):
        """
        Compute distance between two points according to selected metric.
        """
        x1 = np.asarray(x1, dtype=float)
        x2 = np.asarray(x2, dtype=float)

        if self.metric == "euclidean":
            return np.linalg.norm(x1 - x2)

        if self.metric == "manhattan":
            return np.sum(np.abs(x1 - x2))

        if self.metric == "cosine":
            norm_x1 = np.linalg.norm(x1)
            norm_x2 = np.linalg.norm(x2)

            if norm_x1 == 0 or norm_x2 == 0:
                return 1.0

            similarity = np.dot(x1, x2) / (norm_x1 * norm_x2)
            similarity = np.clip(similarity, -1.0, 1.0)
            return 1.0 - similarity

        raise ValueError("Unsupported metric. Choose from: euclidean, manhattan, cosine")

    # --------------------------------------------------------

    def initialize_centroids(self, X):
        """
        Randomly select k unique points from X as initial centroids.
        """
        rng = np.random.default_rng(self.random_state)
        indices = rng.choice(X.shape[0], size=self.k, replace=False)
        return X[indices].astype(float)

    # --------------------------------------------------------

    def assign_clusters(self, X, centroids):
        """
        Assign each point to the nearest centroid.
        """
        labels = []

        for point in X:
            distances = [self._distance(point, centroid) for centroid in centroids]
            labels.append(int(np.argmin(distances)))

        return np.array(labels)

    # --------------------------------------------------------

    def update_centroids(self, X, labels):
        """
        Update centroid positions based on mean of assigned points.
        Empty clusters are reinitialized to a random point.
        """
        centroids = []
        rng = np.random.default_rng(self.random_state)

        for i in range(self.k):
            cluster_points = X[labels == i]

            if len(cluster_points) == 0:
                centroid = X[rng.integers(0, X.shape[0])]
            else:
                centroid = np.mean(cluster_points, axis=0)

            centroids.append(centroid)

        return np.array(centroids, dtype=float)

    # --------------------------------------------------------

    def fit(self, X):
        """
        Fit K-Means to data.
        """
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] == 0 or X.shape[0] < self.k or not np.isfinite(X).all():
            raise ValueError("X must contain at least k finite rows with one or more features.")
        centroids = self.initialize_centroids(X)

        for _ in range(self.max_iter):
            labels = self.assign_clusters(X, centroids)
            new_centroids = self.update_centroids(X, labels)
            shift = centroid_shift(centroids, new_centroids)

            centroids = new_centroids

            if shift < self.tol:
                break

        self.centroids = centroids
        self.labels_ = self.assign_clusters(X, self.centroids)
        return self

    # --------------------------------------------------------

    def predict(self, X):
        """
        Predict cluster labels for given data.
        """
        if self.centroids is None:
            raise ValueError("Model must be fitted before calling predict().")

        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.centroids.shape[1] or not np.isfinite(X).all():
            raise ValueError("X must have the fitted feature count and finite values.")
        return self.assign_clusters(X, self.centroids)

    # --------------------------------------------------------
    # INERTIA
    # --------------------------------------------------------

    def compute_inertia(self, X, labels, centroids):
        """
        Compute Within-Cluster Sum of Squares (WCSS / Inertia).
        Uses squared Euclidean distance as standard inertia measure.
        """
        X = np.asarray(X, dtype=float)
        total = 0.0

        for i, point in enumerate(X):
            centroid = centroids[labels[i]]
            total += np.sum((point - centroid) ** 2)

        return float(total)


# ============================================================
# VISUALIZATION
# ============================================================

def plot_clusters(X, labels, centroids, title):
    plt.figure()
    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', edgecolor='k')

    if centroids is not None:
        plt.scatter(
            centroids[:, 0],
            centroids[:, 1],
            marker='X',
            s=200,
            c='red'
        )

    plt.title(title)
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')


def plot_decision_boundaries(model, X):
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, 0.05),
        np.arange(y_min, y_max, 0.05)
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    Z = model.predict(grid)
    Z = Z.reshape(xx.shape)

    labels = model.predict(X)

    plt.figure()
    plt.contourf(xx, yy, Z, alpha=0.3, cmap='viridis')
    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', edgecolor='k')
    plt.scatter(model.centroids[:, 0], model.centroids[:, 1], marker='X', s=200, c='red')
    plt.title(f"Decision Boundaries ({model.metric})")
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.show()


# ============================================================
# ELBOW METHOD
# ============================================================

def plot_elbow_curve(X, k_values):
    inertias = []

    for k in k_values:
        model = MyKMeans(k=k)
        model.fit(X)
        labels = model.predict(X)
        inertia = model.compute_inertia(X, labels, model.centroids)
        inertias.append(inertia)

    plt.figure()
    plt.plot(list(k_values), inertias, marker='o')
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Inertia')
    plt.title('Elbow Method')
    plt.grid(True)
    plt.show()

    return inertias


# ============================================================
# MAIN DEMO
# ============================================================

def main():
    X = load_iris_dataset()
    metrics = ["euclidean", "manhattan", "cosine"]

    for metric in metrics:
        model = MyKMeans(k=3, metric=metric)
        model.fit(X)
        labels = model.predict(X)
        plot_clusters(X, labels, model.centroids, metric)

    plt.show()

    plot_elbow_curve(X, range(1, 10))


if __name__ == "__main__":
    main()