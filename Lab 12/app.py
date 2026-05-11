from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import pandas as pd
from pathlib import Path


# ============================================================
# Flask Application Setup
# ============================================================

app = Flask(__name__)

MODEL_FILE = "model.joblib"
FEATURE_NAMES = ["age", "income", "hour", "leak_feature"]


# ============================================================
# Model Loading
# ============================================================

def load_model():
    """
    Load the serialized machine learning model from disk.

    Returns:
        Trained model if model.joblib exists, otherwise None.
    """
    model_path = Path(MODEL_FILE)

    try:
        model = joblib.load(model_path)
        return model
    except FileNotFoundError:
        print("Error: model.joblib file was not found.")
        return None
    except Exception as e:
        print(f"Error loading model: {e}")
        return None


model = load_model()


# ============================================================
# Helper Function
# ============================================================

def prepare_features(age, income, hour, leak_feature):
    """
    Convert user input into the correct model input format.

    Args:
        age: User age
        income: User income
        hour: Hour value
        leak_feature: Leak feature value

    Returns:
        pd.DataFrame: One-row dataframe with correct feature names.
    """
    features = np.array([
        float(age),
        float(income),
        float(hour),
        float(leak_feature)
    ]).reshape(1, -1)

    input_data = pd.DataFrame(features, columns=FEATURE_NAMES)
    return input_data


# ============================================================
# Routes
# ============================================================

@app.route("/", methods=["GET"])
def home():
    """
    Home route that displays the input form.
    """
    return render_template("index.html", prediction=None, error=None)


@app.route("/predict", methods=["POST"])
def predict():
    """
    Prediction route.

    This route supports:
    1. Form input from the webpage
    2. JSON input for API testing

    Expected JSON:
        {
            "features": [age, income, hour, leak_feature]
        }

    Expected form fields:
        age, income, hour, leak_feature
    """
    if model is None:
        error_message = "Model not loaded. Please make sure model.joblib exists."

        if request.is_json:
            return jsonify({"error": error_message}), 503

        return render_template("index.html", prediction=None, error=error_message)

    try:
        # ----------------------------------------------------
        # Case 1: JSON API request
        # ----------------------------------------------------
        if request.is_json:
            data = request.get_json()

            if "features" not in data:
                return jsonify({"error": "Missing 'features' key."}), 422

            features = data["features"]

            if len(features) != 4:
                return jsonify({
                    "error": "Exactly 4 features are required: age, income, hour, leak_feature."
                }), 422

            input_data = pd.DataFrame([features], columns=FEATURE_NAMES)
            prediction = model.predict(input_data)

            return jsonify({"prediction": int(prediction[0])})

        # ----------------------------------------------------
        # Case 2: HTML form request
        # ----------------------------------------------------
        age = request.form.get("age")
        income = request.form.get("income")
        hour = request.form.get("hour")
        leak_feature = request.form.get("leak_feature")

        if not age or not income or not hour or not leak_feature:
            return render_template(
                "index.html",
                prediction=None,
                error="Please fill in all input fields."
            )

        input_data = prepare_features(age, income, hour, leak_feature)
        prediction = model.predict(input_data)

        return render_template(
            "index.html",
            prediction=int(prediction[0]),
            error=None
        )

    except ValueError:
        error_message = "Invalid input. Please enter numeric values only."

        if request.is_json:
            return jsonify({"error": error_message}), 422

        return render_template("index.html", prediction=None, error=error_message)

    except Exception as e:
        error_message = f"Prediction error: {e}"

        if request.is_json:
            return jsonify({"error": error_message}), 500

        return render_template("index.html", prediction=None, error=error_message)


# ============================================================
# Run Application
# ============================================================

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)