"""
Lab 4 Starter Code (Completed)
Hard vs Soft Margin using C, Hinge Loss and Kernels

This version fills in:
- hinge_loss()
- part_A_effect_of_C()
- part_B_noise_sensitivity()
- part_C_hinge_analysis()
- part_D_kernels()

It keeps dataset functions unchanged (as required).
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC

# ============================================================
# DATASETS (DETERMINISTIC)  (DO NOT MODIFY)
# ============================================================

def dataset_clean():
    X = np.array([
        [3,3],[4,3],[3,4],[5,4],[4,5],
        [1,1],[2,1],[1,2],[2,2],[2,3]
    ])
    y = np.array([1,1,1,1,1,-1,-1,-1,-1,-1])
    return X,y


def dataset_overlap():
    X = np.array([
        [3,3],[4,3],[3,4],[5,4],[4,5],
        [2.5,2.5],[2.7,2.3],
        [1,1],[2,1],[1,2],[2,2],[2,3]
    ])
    y = np.array([1,1,1,1,1,1,-1,-1,-1,-1,-1,-1])
    return X,y


def dataset_noisy():
    X,y = dataset_clean()
    y[0] = -1
    y[3] = -1
    return X,y

# ============================================================
# MODEL TRAINING
# ============================================================

def train_svm(X, y, C=1, kernel='linear'):
    model = SVC(kernel=kernel, C=C)
    model.fit(X, y)
    return model

# ============================================================
# HINGE LOSS
# ============================================================

def hinge_loss(X, y, w, b):
    """
    Total hinge loss for linear decision function f(x)=w^T x + b.
    y must be in {-1, +1}.
    """
    scores = X @ w + b
    losses = np.maximum(0.0, 1.0 - y * scores)
    return float(np.sum(losses))

# ============================================================
# EXTRACT MODEL PARAMETERS
# ============================================================

def get_w_b(model):
    w = model.coef_[0]
    b = model.intercept_[0]
    return w, b

# ============================================================
# PLOTTING HELPERS (original, not copied)
# ============================================================

def _plot_points(ax, X, y, title=""):
    pos = y == 1
    neg = y == -1
    ax.scatter(X[pos, 0], X[pos, 1], marker='o', label='+1')
    ax.scatter(X[neg, 0], X[neg, 1], marker='s', label='-1')
    ax.set_title(title)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")


def _mesh_for_data(X, pad=1.2, step=0.02):
    x_min, x_max = X[:, 0].min() - pad, X[:, 0].max() + pad
    y_min, y_max = X[:, 1].min() - pad, X[:, 1].max() + pad
    xx, yy = np.meshgrid(np.arange(x_min, x_max, step),
                         np.arange(y_min, y_max, step))
    grid = np.c_[xx.ravel(), yy.ravel()]
    return xx, yy, grid


def _plot_decision_and_margins(ax, model, X, y, show_margins=True, title=""):
    """
    Works for linear + non-linear kernels.
    For linear kernel: also draws margin lines f(x)=±1.
    """
    _plot_points(ax, X, y, title=title)

    xx, yy, grid = _mesh_for_data(X)
    Z = model.decision_function(grid).reshape(xx.shape)

    # Decision boundary (0) + margins (-1, +1) using contours
    if show_margins:
        ax.contour(xx, yy, Z, levels=[-1, 0, 1], linestyles=['--', '-', '--'])
    else:
        ax.contour(xx, yy, Z, levels=[0], linestyles=['-'])

    # Highlight support vectors
    sv = model.support_vectors_
    ax.scatter(sv[:, 0], sv[:, 1], facecolors='none', edgecolors='k',
               linewidths=1.2, label='Support Vectors')

    ax.legend(loc="best")


def _pretty_table(rows, headers):
    """
    Simple console table printer (no external libs).
    rows: list of lists/tuples
    """
    rows_str = [[str(x) for x in r] for r in rows]
    widths = [len(h) for h in headers]
    for r in rows_str:
        widths = [max(w, len(cell)) for w, cell in zip(widths, r)]

    def fmt_row(r):
        return " | ".join(cell.ljust(w) for cell, w in zip(r, widths))

    line = "-+-".join("-" * w for w in widths)
    print(fmt_row(headers))
    print(line)
    for r in rows_str:
        print(fmt_row(r))
    print()

# ============================================================
# PART A
# ============================================================

def part_A_effect_of_C():
    """
    D1 and D2 with C = 0.01, 1, 1000
    Plot decision boundary + margins for each C.
    """
    C_values = [0.01, 1, 1000]

    # ---- Dataset D1 (clean) ----
    X1, y1 = dataset_clean()
    fig1, axes1 = plt.subplots(1, 3, figsize=(15, 4))
    fig1.suptitle("Part A (D1: Clean Separable) — Effect of C", fontsize=12)

    for ax, C in zip(axes1, C_values):
        model = train_svm(X1, y1, C=C, kernel='linear')
        _plot_decision_and_margins(
            ax, model, X1, y1,
            show_margins=True,
            title=f"C = {C}"
        )

    plt.tight_layout()
    plt.show()

    # ---- Dataset D2 (overlap) ----
    X2, y2 = dataset_overlap()
    fig2, axes2 = plt.subplots(1, 3, figsize=(15, 4))
    fig2.suptitle("Part A (D2: Overlapping) — Effect of C", fontsize=12)

    for ax, C in zip(axes2, C_values):
        model = train_svm(X2, y2, C=C, kernel='linear')
        _plot_decision_and_margins(
            ax, model, X2, y2,
            show_margins=True,
            title=f"C = {C}"
        )

    plt.tight_layout()
    plt.show()

# ============================================================
# PART B
# ============================================================

def part_B_noise_sensitivity():
    """
    D3 with very large C vs small C on same figure.
    """
    X, y = dataset_noisy()

    C_small = 0.01
    C_large = 1000

    m_small = train_svm(X, y, C=C_small, kernel='linear')
    m_large = train_svm(X, y, C=C_large, kernel='linear')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Part B (D3: Noisy) — Noise Sensitivity", fontsize=12)

    _plot_decision_and_margins(
        axes[0], m_small, X, y,
        show_margins=True,
        title=f"Small C = {C_small}"
    )

    _plot_decision_and_margins(
        axes[1], m_large, X, y,
        show_margins=True,
        title=f"Very Large C = {C_large}"
    )

    plt.tight_layout()
    plt.show()

# ============================================================
# PART C
# ============================================================

def part_C_hinge_analysis():
    """
    Use dataset_overlap and compute:
    - total hinge loss
    - number of support vectors
    For C in [0.01, 0.1, 1, 10, 100]
    Also plot boundaries.
    """
    X, y = dataset_overlap()
    C_values = [0.01, 0.1, 1, 10, 100]

    results = []

    fig, axes = plt.subplots(1, len(C_values), figsize=(4 * len(C_values), 4))
    fig.suptitle("Part C (D2: Overlapping) — Decision Boundary vs C", fontsize=12)

    for i, C in enumerate(C_values):
        model = train_svm(X, y, C=C, kernel='linear')
        w, b = get_w_b(model)

        total_loss = hinge_loss(X, y, w, b)
        n_sv = len(model.support_)

        results.append([C, f"{total_loss:.4f}", n_sv])

        _plot_decision_and_margins(
            axes[i], model, X, y,
            show_margins=True,
            title=f"C={C}\nSV={n_sv}"
        )

    plt.tight_layout()
    plt.show()

    print("Part C Table: C vs Total Hinge Loss vs # Support Vectors")
    _pretty_table(results, headers=["C", "Total HingeLoss", "# Support Vectors"])

    # Quick analysis notes (printed so you can paste into report observations)
    print("Quick Observations (use in report):")
    print("- As C increases, the model penalizes violations more strongly, so hinge loss typically decreases.")
    print("- Larger C pushes behavior closer to hard-margin (tries to fit training points with fewer violations).")
    print("- Smaller C tolerates more margin violations (wider margin, more regularization).")
    print()

# ============================================================
# PART D
# ============================================================

def generate_circles():
    from sklearn.datasets import make_circles
    X, y = make_circles(n_samples=200, noise=0.05, factor=0.5, random_state=0)
    y[y == 0] = -1
    return X, y


def part_D_kernels():
    """
    Concentric circles + kernels:
    - linear
    - poly
    - rbf
    """
    X, y = generate_circles()

    configs = [
        ("linear", {"kernel": "linear", "C": 1}),
        ("poly (deg=3)", {"kernel": "poly", "degree": 3, "C": 1}),
        ("rbf", {"kernel": "rbf", "gamma": "scale", "C": 1}),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Part D — Kernel Trick on Concentric Circles", fontsize=12)

    for ax, (name, params) in zip(axes, configs):
        model = SVC(**params)
        model.fit(X, y)

        # For kernels, margins are still meaningful via decision_function contours
        _plot_decision_and_margins(
            ax, model, X, y,
            show_margins=True,
            title=name
        )

    plt.tight_layout()
    plt.show()

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    part_A_effect_of_C()
    part_B_noise_sensitivity()
    part_C_hinge_analysis()
    part_D_kernels()