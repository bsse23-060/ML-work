"""
Lab 7 Solution
Agglomerative Clustering from Scratch
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs


# ============================================================
# DATASET
# ============================================================

def generate_dataset():
    X, _ = make_blobs(
        n_samples=100,
        centers=3,
        cluster_std=1.2,
        random_state=42
    )
    return X


# ============================================================
# PART A: Distance Matrix
# ============================================================

def compute_distance_matrix(X):
    """
    Compute pairwise Euclidean distance matrix.
    Returns an NxN symmetric matrix with zeros on diagonal.
    """
    n = len(X)
    D = np.zeros((n, n))

    for i in range(n):
        for j in range(i + 1, n):
            dist = np.sqrt(np.sum((X[i] - X[j]) ** 2))
            D[i, j] = dist
            D[j, i] = dist  # symmetric

    return D


# ============================================================
# PART B: Linkage Distance
# ============================================================

def linkage_distance(cluster1, cluster2, X, method="single"):
    """
    Compute distance between two clusters using the specified linkage method.

    cluster1, cluster2: lists of point indices
    X: dataset
    method: 'single', 'complete', or 'average'
    """
    distances = []
    for i in cluster1:
        for j in cluster2:
            dist = np.sqrt(np.sum((X[i] - X[j]) ** 2))
            distances.append(dist)

    distances = np.array(distances)

    if method == "single":
        return np.min(distances)
    elif method == "complete":
        return np.max(distances)
    elif method == "average":
        return np.mean(distances)
    else:
        raise ValueError(f"Unknown linkage method: {method}")


# ============================================================
# PART C: Find Closest Clusters
# ============================================================

def find_closest_clusters(clusters, X, method):
    """
    Find the two closest clusters.
    Returns: (index_i, index_j, distance)
    """
    min_dist = np.inf
    best_i, best_j = -1, -1

    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            d = linkage_distance(clusters[i], clusters[j], X, method)
            if d < min_dist:
                min_dist = d
                best_i, best_j = i, j

    return best_i, best_j, min_dist


# ============================================================
# MODEL
# ============================================================

class MyAgglomerative:

    def __init__(self, n_clusters=3, linkage="single"):
        self.n_clusters = n_clusters
        self.linkage = linkage
        self.labels_ = None
        self.history_ = []

    def fit(self, X):
        n = len(X)

        # Initialize: each point is its own cluster
        clusters = [[i] for i in range(n)]

        # Each cluster in the list gets a node ID.
        # Leaf nodes are 0..n-1; merged nodes start from n.
        node_ids = list(range(n))   # node_ids[k] = scipy node id of clusters[k]
        next_id = n                 # next available node id for a merged cluster

        self.history_ = []
        final_clusters = None       # clusters snapshot at n_clusters

        # Merge all the way down to 1 — scipy dendrogram requires n-1 complete merges.
        # We capture the label assignment snapshot when we first hit n_clusters.
        while len(clusters) > 1:

            # Snapshot clusters for label assignment when we reach the target
            if len(clusters) == self.n_clusters and final_clusters is None:
                final_clusters = [list(c) for c in clusters]

            # Find closest pair of clusters (by list index)
            i, j, dist = find_closest_clusters(clusters, X, self.linkage)

            # Record merge in scipy linkage format: (left_id, right_id, dist, size)
            id_left  = node_ids[i]
            id_right = node_ids[j]
            size     = len(clusters[i]) + len(clusters[j])
            self.history_.append((id_left, id_right, dist, size))

            # Build merged cluster
            new_cluster = clusters[i] + clusters[j]

            # Remove old clusters — remove higher index first to keep indices valid
            if i < j:
                clusters.pop(j)
                clusters.pop(i)
                node_ids.pop(j)
                node_ids.pop(i)
            else:
                clusters.pop(i)
                clusters.pop(j)
                node_ids.pop(i)
                node_ids.pop(j)

            # Append new merged cluster and assign it the next fresh node id
            clusters.append(new_cluster)
            node_ids.append(next_id)
            next_id += 1

        # If n_clusters == 1, snapshot was never taken above; use the final state
        if final_clusters is None:
            final_clusters = [list(c) for c in clusters]

        # Assign integer labels to all data points based on the n_clusters snapshot
        self.labels_ = np.zeros(n, dtype=int)
        for label, cluster in enumerate(final_clusters):
            for point_idx in cluster:
                self.labels_[point_idx] = label

    def predict(self, X):
        return self.labels_


# ============================================================
# VISUALIZATION
# ============================================================

def plot_clusters(X, labels, title, ax=None):
    if ax is None:
        plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='Set1', s=50,
                    edgecolors='k', linewidths=0.4)
        plt.title(title, fontsize=13, fontweight='bold')
        plt.xlabel("Feature 1")
        plt.ylabel("Feature 2")
    else:
        ax.scatter(X[:, 0], X[:, 1], c=labels, cmap='Set1', s=50,
                   edgecolors='k', linewidths=0.4)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")


# ============================================================
# DENDROGRAM (BONUS - Part E)
# ============================================================

def plot_dendrogram(history):
    """
    Plot a dendrogram from merge history.
    history: list of (id_i, id_j, distance, size)
    """
    from scipy.cluster.hierarchy import dendrogram

    linkage_matrix = np.array(history, dtype=float)

    plt.figure(figsize=(12, 5))
    dendrogram(linkage_matrix, leaf_rotation=90, leaf_font_size=6)
    plt.title("Dendrogram (Agglomerative Clustering)", fontsize=13, fontweight='bold')
    plt.xlabel("Sample Index")
    plt.ylabel("Distance")
    plt.tight_layout()
    plt.savefig("dendrogram.png", dpi=150)
    plt.show()
    print("Dendrogram saved as dendrogram.png")


# ============================================================
# PART F: Comparison with sklearn (Bonus)
# ============================================================

def compare_with_sklearn(X):
    from sklearn.cluster import AgglomerativeClustering

    linkage_methods = ["single", "complete", "average"]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle("Linkage Method Comparison: Custom vs sklearn",
                 fontsize=14, fontweight='bold')

    for col, method in enumerate(linkage_methods):
        # Custom
        model_custom = MyAgglomerative(n_clusters=3, linkage=method)
        model_custom.fit(X)
        labels_custom = model_custom.predict(X)

        # sklearn
        model_sk = AgglomerativeClustering(n_clusters=3, linkage=method)
        labels_sk = model_sk.fit_predict(X)

        plot_clusters(X, labels_custom,
                      f"Custom: {method.capitalize()} Linkage", ax=axes[0, col])
        plot_clusters(X, labels_sk,
                      f"sklearn: {method.capitalize()} Linkage", ax=axes[1, col])

    plt.tight_layout()
    plt.savefig("comparison_sklearn.png", dpi=150)
    plt.show()
    print("Comparison plot saved as comparison_sklearn.png")


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 55)
    print("  Lab 7: Agglomerative Clustering from Scratch")
    print("=" * 55)

    X = generate_dataset()
    print(f"\nDataset shape: {X.shape}")

    # ── Part A: Distance Matrix ──────────────────────────────
    print("\n[Part A] Computing distance matrix...")
    D = compute_distance_matrix(X)
    print(f"  Shape     : {D.shape}")
    print(f"  Symmetric : {np.allclose(D, D.T)}")
    print(f"  Zero diag : {np.allclose(np.diag(D), 0)}")

    # ── Part B & C: Quick sanity checks ─────────────────────
    print("\n[Part B] Linkage distances (cluster [0,1] vs [2,3]):")
    small = np.array([[0, 0], [1, 1], [5, 5], [6, 6]])
    for m in ["single", "complete", "average"]:
        d = linkage_distance([0, 1], [2, 3], small, m)
        print(f"  {m:10s}: {d:.4f}")

    # ── Part D: Fit all three linkage methods ────────────────
    linkage_methods = ["single", "complete", "average"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Custom Agglomerative Clustering — Linkage Comparison",
                 fontsize=13, fontweight='bold')

    for ax, method in zip(axes, linkage_methods):
        print(f"\n[Part D] Fitting with {method} linkage...")
        model = MyAgglomerative(n_clusters=3, linkage=method)
        model.fit(X)
        labels = model.predict(X)
        unique = np.unique(labels)
        print(f"  Unique labels : {unique}  "
              f"| Cluster sizes: {[np.sum(labels == l) for l in unique]}")
        plot_clusters(X, labels, f"{method.capitalize()} Linkage", ax=ax)

    plt.tight_layout()
    plt.savefig("clusters_all_linkages.png", dpi=150)
    plt.show()
    print("\nCluster plot saved as clusters_all_linkages.png")

    # ── Part E: Dendrogram (Bonus) ───────────────────────────
    print("\n[Part E] Plotting dendrogram...")
    model_avg = MyAgglomerative(n_clusters=3, linkage="average")
    model_avg.fit(X)
    plot_dendrogram(model_avg.history_)

    # ── Part F: Comparison with sklearn (Bonus) ──────────────
    print("\n[Part F] Comparing with sklearn...")
    compare_with_sklearn(X)

    print("\nAll done! Check the PNG files for saved plots.")


if __name__ == "__main__":
    main()