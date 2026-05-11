import numpy as np
import lab9_solution as lab


def print_header(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def print_result(method, acc, f1, extra=""):
    print(f"{method:<25} Accuracy = {acc:.6f} | F1 = {f1:.6f} {extra}")


def evaluate_on_same_data(model, X, y):
    acc, f1 = lab.evaluate_model(model, X, y)
    y_pred = model.predict(X)
    predicted_fraud = int(np.sum(y_pred == 1))
    return acc, f1, predicted_fraud


def run_dataset(name, load_func):
    X, y = load_func()

    print_header(f"DATASET {name}")
    print(f"Original shape: X = {X.shape}, y = {y.shape}")
    print(f"Original class counts: {np.bincount(y)}")

    # 1) Standard Logistic Regression
    model = lab.train_logistic(X, y)
    acc, f1, pred_fraud = evaluate_on_same_data(model, X, y)
    print_result("Standard Logistic", acc, f1, f"| Predicted fraud = {pred_fraud}")

    # 2) SMOTE
    X_sm, y_sm = lab.apply_smote(X, y)
    model_sm = lab.train_logistic(X_sm, y_sm)
    acc_sm, f1_sm, pred_fraud_sm = evaluate_on_same_data(model_sm, X_sm, y_sm)
    print(f"SMOTE new shape: X = {X_sm.shape}, y = {y_sm.shape}")
    print(f"SMOTE class counts: {np.bincount(y_sm)}")
    print_result("SMOTE Logistic", acc_sm, f1_sm, f"| Predicted fraud = {pred_fraud_sm}")

    # 3) SMOTEENN
    X_se, y_se = lab.apply_smoteenn(X, y)
    model_se = lab.train_logistic(X_se, y_se)
    acc_se, f1_se, pred_fraud_se = evaluate_on_same_data(model_se, X_se, y_se)
    print(f"SMOTEENN new shape: X = {X_se.shape}, y = {y_se.shape}")
    print(f"SMOTEENN class counts: {np.bincount(y_se)}")
    print_result("SMOTEENN Logistic", acc_se, f1_se, f"| Predicted fraud = {pred_fraud_se}")

    # 4) Weighted Logistic Regression
    print("\nClass weight experiments:")
    weights_to_test = [
        ("balanced", "balanced"),
        ("{0:1, 1:2}", {0: 1, 1: 2}),
        ("{0:1, 1:3}", {0: 1, 1: 3}),
        ("{0:1, 1:5}", {0: 1, 1: 5}),
        ("{0:1, 1:8}", {0: 1, 1: 8}),
        ("{0:1, 1:10}", {0: 1, 1: 10}),
    ]

    for label, cw in weights_to_test:
        model_w = lab.LogisticRegression(max_iter=1000, class_weight=cw, random_state=42)
        model_w.fit(X, y)
        acc_w, f1_w = lab.evaluate_model(model_w, X, y)
        y_pred_w = model_w.predict(X)
        pred_fraud_w = int(np.sum(y_pred_w == 1))
        print_result(f"Weight {label}", acc_w, f1_w, f"| Predicted fraud = {pred_fraud_w}")


if __name__ == "__main__":
    run_dataset("60:40", lab.load_dataset_60_40)
    run_dataset("90:10", lab.load_dataset_90_10)