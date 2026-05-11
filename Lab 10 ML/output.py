import time
import pandas as pd
import numpy as np

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from lab10_starter import (
    load_data,
    run_grid_search,
    run_random_search,
    run_optuna,
    evaluate_cv,
    target_encode,
    kfold_target_encode,
    encode_cyclical
)


def print_heading(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def prepare_train_test(X_train, X_test):
    """
    One-hot encode train/test separately and align columns.
    """
    if isinstance(X_train, pd.DataFrame):
        X_train = pd.get_dummies(X_train.copy())
        X_test = pd.get_dummies(X_test.copy())
        X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0)
    return X_train, X_test


def main():
    # =========================
    # LOAD DATA
    # =========================
    X, y = load_data("lab10_data.csv")
    df = pd.read_csv("lab10_data.csv")

    print_heading("LAB 10 RESULTS")
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")

    # Clean version without leakage feature for fair modeling
    X_clean = X.drop(columns=["leak_feature"], errors="ignore")

    # =========================
    # TASK 1: GRID SEARCH
    # =========================
    print_heading("Task 1: Grid Search")

    start = time.time()
    best_grid_model = run_grid_search(X_clean, y)
    grid_time = time.time() - start

    grid_mean, grid_std = evaluate_cv(best_grid_model, X_clean, y)

    print("Best Grid Search model:")
    print(best_grid_model)
    print(f"Best max_depth: {best_grid_model.get_params()['max_depth']}")
    print(f"Best min_samples_split: {best_grid_model.get_params()['min_samples_split']}")
    print(f"Best CV Accuracy: {grid_mean:.3f}")
    print(f"CV Std Dev: {grid_std:.3f}")
    print(f"Runtime: {grid_time:.2f} seconds")

    # =========================
    # TASK 2: RANDOM SEARCH
    # =========================
    print_heading("Task 2: Random Search")

    start = time.time()
    best_random_model = run_random_search(X_clean, y)
    random_time = time.time() - start

    random_mean, random_std = evaluate_cv(best_random_model, X_clean, y)

    print("Best Random Search model:")
    print(best_random_model)
    print(f"Best max_depth: {best_random_model.get_params()['max_depth']}")
    print(f"Best min_samples_split: {best_random_model.get_params()['min_samples_split']}")
    print(f"Best CV Accuracy: {random_mean:.3f}")
    print(f"CV Std Dev: {random_std:.3f}")
    print(f"Runtime: {random_time:.2f} seconds")

    # =========================
    # TASK 3: OPTUNA
    # =========================
    print_heading("Task 3: Optuna")

    try:
        start = time.time()
        best_optuna_params = run_optuna(X_clean, y)
        optuna_time = time.time() - start

        print("Best Optuna parameters:")
        print(best_optuna_params)
        print(f"Runtime: {optuna_time:.2f} seconds")

        optuna_model = DecisionTreeClassifier(
            random_state=42,
            max_depth=best_optuna_params["max_depth"],
            min_samples_split=best_optuna_params["min_samples_split"]
        )
        optuna_mean, optuna_std = evaluate_cv(optuna_model, X_clean, y)
        print(f"Best CV Accuracy: {optuna_mean:.3f}")
        print(f"CV Std Dev: {optuna_std:.3f}")

    except ImportError:
        print("Optuna is not installed. Run: pip install optuna")

    # =========================
    # TASK 4 + 5: CROSS VALIDATION
    # =========================
    print_heading("Task 4 & 5: Cross-Validation vs Train/Test Split")

    final_model = DecisionTreeClassifier(
        random_state=42,
        max_depth=best_grid_model.get_params()["max_depth"],
        min_samples_split=best_grid_model.get_params()["min_samples_split"]
    )

    # Single train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_clean, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train_ready, X_test_ready = prepare_train_test(X_train, X_test)

    final_model.fit(X_train_ready, y_train)
    y_pred = final_model.predict(X_test_ready)
    split_acc = accuracy_score(y_test, y_pred)

    # Cross-validation
    cv_mean, cv_std = evaluate_cv(final_model, X_clean, y)

    print(f"Train/Test Split Accuracy: {split_acc:.3f}")
    print(f"5-Fold CV Mean Accuracy: {cv_mean:.3f}")
    print(f"5-Fold CV Std Dev: {cv_std:.3f}")

    # =========================
    # TASK 6: NAIVE TARGET ENCODING
    # =========================
    print_heading("Task 6: Naive Target Encoding")

    df_naive = df.drop(columns=["leak_feature"], errors="ignore").copy()
    df_naive["city_encoded"] = target_encode(df_naive, "city", "target")

    X_naive = df_naive[["age", "income", "hour", "city_encoded"]]
    y_naive = df_naive["target"]

    naive_model = DecisionTreeClassifier(random_state=42)
    naive_mean, naive_std = evaluate_cv(naive_model, X_naive, y_naive)

    print("City mean target values:")
    print(df_naive.groupby("city")["target"].mean())
    print(f"Naive Target Encoding CV Accuracy: {naive_mean:.3f}")
    print(f"Naive Target Encoding CV Std Dev: {naive_std:.3f}")

    # =========================
    # TASK 7: K-FOLD TARGET ENCODING
    # =========================
    print_heading("Task 7: K-Fold Target Encoding")

    df_kfold = df.drop(columns=["leak_feature"], errors="ignore").copy()
    df_kfold["city_encoded"] = kfold_target_encode(df_kfold, "city", "target", n_splits=5)

    X_kfold = df_kfold[["age", "income", "hour", "city_encoded"]]
    y_kfold = df_kfold["target"]

    kfold_model = DecisionTreeClassifier(random_state=42)
    kfold_mean, kfold_std = evaluate_cv(kfold_model, X_kfold, y_kfold)

    print(f"K-Fold Target Encoding CV Accuracy: {kfold_mean:.3f}")
    print(f"K-Fold Target Encoding CV Std Dev: {kfold_std:.3f}")

    # =========================
    # TASK 8 + 9: DATA LEAKAGE
    # =========================
    print_heading("Task 8 & 9: Data Leakage")

    X_with_leak = X.copy()
    X_without_leak = X.drop(columns=["leak_feature"], errors="ignore")

    leak_model = DecisionTreeClassifier(random_state=42)

    with_leak_mean, with_leak_std = evaluate_cv(leak_model, X_with_leak, y)
    without_leak_mean, without_leak_std = evaluate_cv(leak_model, X_without_leak, y)

    print("Leakage feature identified: leak_feature")
    print(f"With leak_feature -> CV Accuracy: {with_leak_mean:.3f}, Std: {with_leak_std:.3f}")
    print(f"Without leak_feature -> CV Accuracy: {without_leak_mean:.3f}, Std: {without_leak_std:.3f}")

    # =========================
    # TASK 10 + 11: CYCLICAL FEATURES
    # =========================
    print_heading("Task 10 & 11: Cyclical Encoding")

    df_before = df.drop(columns=["leak_feature"], errors="ignore").copy()
    X_before = df_before[["age", "income", "city", "hour"]]
    y_before = df_before["target"]

    before_model = DecisionTreeClassifier(random_state=42)
    before_mean, before_std = evaluate_cv(before_model, X_before, y_before)

    df_after = df.drop(columns=["leak_feature"], errors="ignore").copy()
    sin_hour, cos_hour = encode_cyclical(df_after["hour"], 24)
    df_after["hour_sin"] = sin_hour
    df_after["hour_cos"] = cos_hour

    X_after = df_after[["age", "income", "city", "hour_sin", "hour_cos"]]
    y_after = df_after["target"]

    after_model = DecisionTreeClassifier(random_state=42)
    after_mean, after_std = evaluate_cv(after_model, X_after, y_after)

    print(f"Before cyclical encoding -> CV Accuracy: {before_mean:.3f}, Std: {before_std:.3f}")
    print(f"After cyclical encoding -> CV Accuracy: {after_mean:.3f}, Std: {after_std:.3f}")

    print_heading("Summary")
    print("1. Grid Search and Random Search tuned the Decision Tree.")
    print("2. Optuna performed Bayesian optimization.")
    print("3. Cross-validation provided a reliable estimate.")
    print("4. Naive target encoding is leakage-prone.")
    print("5. K-Fold target encoding is safer.")
    print("6. leak_feature caused leakage and should be removed.")
    print("7. Cyclical encoding transformed hour into sin/cos features.")


if __name__ == "__main__":
    main()