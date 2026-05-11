# ============================================================
# Imports
# ============================================================

# pathlib is used to handle file paths in a clean and OS-independent way
from pathlib import Path

# pandas is used for loading and handling tabular data from CSV files
import pandas as pd

# numpy is used for numerical operations and converting input features into arrays
import numpy as np

# joblib is used to save and load the trained machine learning model
import joblib

# DecisionTreeClassifier is the machine learning model used in this lab
from sklearn.tree import DecisionTreeClassifier

# accuracy_score is used to evaluate how many predictions are correct
from sklearn.metrics import accuracy_score

# FastAPI is used to create an API so the trained model can receive input and return predictions
# HTTPException is used to return proper error messages if something goes wrong
from fastapi import FastAPI, HTTPException


# ============================================================
# MLflow Import
# ============================================================

# MLflow is used for experiment tracking, such as logging parameters, metrics, and models.
# Since MLflow may not be installed on every system, it is imported inside a try-except block.
try:
    import mlflow
    import mlflow.sklearn

    # This flag tells the program that MLflow is available
    MLFLOW_AVAILABLE = True

except ModuleNotFoundError:
    # If MLflow is not installed, the program will not stop.
    # Instead, it will skip MLflow logging and continue training the model normally.
    mlflow = None
    MLFLOW_AVAILABLE = False


# ============================================================
# Constants
# ============================================================

# Name of the CSV dataset file that will be loaded
DATA_FILE = "lab10_data.csv"

# Name of the file where the trained model will be saved
MODEL_FILE = "model.joblib"

# Minimum expected accuracy for the model
expected_accuracy = 0.8


# ============================================================
# Helper Function
# ============================================================

def resolve_file_path(filename):
    """
    This function checks where the required file exists.

    It first checks the current working directory.
    If the file is not found there, it checks the folder where this Python script is saved.

    This makes the code more reliable because the file can still be found
    even if the program is run from a different terminal location.
    """

    # Checks if the file exists in the current directory
    current_path = Path(filename)

    # Checks if the file exists in the same folder as this Python script
    script_path = Path(__file__).resolve().parent / filename

    # If the file exists in the current folder, return that path
    if current_path.exists():
        return current_path

    # If the file exists in the script folder, return that path
    if script_path.exists():
        return script_path

    # If the file is not found, return the current path anyway.
    # Later, pandas or joblib will raise an error if the file truly does not exist.
    return current_path


# ============================================================
# ML Pipeline
# ============================================================

def load_data():
    """
    This function loads the dataset from the CSV file.

    In the viva, you can say:
    This is the first step of the machine learning pipeline,
    where raw data is loaded into a pandas DataFrame.
    """

    # Find the correct path of the data file
    data_path = resolve_file_path(DATA_FILE)

    # Read the CSV file into a DataFrame
    df = pd.read_csv(data_path)

    # Return the loaded dataset
    return df


def preprocess_data(df):
    """
    This function prepares the raw data before training.

    Main preprocessing steps:
    1. Remove the city column because it is non-numeric or not needed.
    2. Separate features X from the target y.
    3. Keep only numeric columns for model training.
    4. Fill missing values using the median if any missing values exist.

    In the viva, you can say:
    Preprocessing is important because machine learning models require clean
    and suitable input data.
    """

    # Drop the city column because the model expects numeric features
    df = df.drop("city", axis=1)

    # X contains input features used for prediction
    X = df.drop("target", axis=1)

    # y contains the target/output class that the model needs to predict
    y = df["target"]

    # Select only numeric columns from X
    # This prevents errors because Decision Tree needs numerical input
    X = X.select_dtypes(include=["number"])

    # Check if there are any missing values in the feature data
    if X.isnull().any().any():

        # Fill missing values with the median of each column
        # Median is used because it is less affected by extreme values than mean
        X = X.fillna(X.median())

    # Return the cleaned features and target
    return X, y


def train_model(X, y):
    """
    This function trains the Decision Tree classifier.

    In the viva, you can say:
    A Decision Tree works by splitting the data based on feature values
    to make classification decisions.
    """

    # Create a Decision Tree model with selected hyperparameters
    model = DecisionTreeClassifier(

        # random_state makes the output reproducible
        random_state=42,

        # gini is the splitting criterion used to measure impurity
        criterion="gini",

        # max_depth limits the tree depth to avoid overfitting
        max_depth=3,

        # Minimum number of samples required to split an internal node
        min_samples_split=2,

        # Minimum number of samples required at a leaf node
        min_samples_leaf=1
    )

    # Train the model using features X and target y
    model.fit(X, y)

    # Return the trained model
    return model


def evaluate_model(model, X, y):
    """
    This function evaluates the trained model using accuracy.

    Accuracy means:
    Correct predictions / Total predictions

    In this code, the model is evaluated on the same data used for training.
    So, this is training accuracy, not test accuracy.
    """

    # Use the trained model to make predictions on X
    predictions = model.predict(X)

    # Compare predicted values with actual target values
    accuracy = accuracy_score(y, predictions)

    # Return the calculated accuracy
    return accuracy


def run_pipeline():
    """
    This function runs the complete machine learning pipeline.

    Steps:
    1. Load the dataset.
    2. Preprocess the data.
    3. Train the Decision Tree model.
    4. Evaluate the model.
    5. Log details using MLflow if MLflow is installed.
    6. Save the trained model using joblib.

    In the viva, you can say:
    This function connects all parts of the ML workflow into one complete pipeline.
    """

    # The global keyword allows us to update the model variable outside this function
    # so FastAPI can use the trained model later for predictions.
    global model

    # Load the dataset
    df = load_data()

    # Preprocess the dataset into features and target
    X, y = preprocess_data(df)

    # If MLflow is installed, use it to track the experiment
    if MLFLOW_AVAILABLE:

        # Start an MLflow run to log parameters, metrics, and model artifacts
        with mlflow.start_run(run_name="lab11_decision_tree", nested=True):

            # Train the model
            trained_model = train_model(X, y)

            # Evaluate the trained model
            accuracy = evaluate_model(trained_model, X, y)

            # Log model parameters in MLflow
            mlflow.log_param("model_type", "DecisionTreeClassifier")
            mlflow.log_param("criterion", trained_model.criterion)
            mlflow.log_param("max_depth", trained_model.max_depth)
            mlflow.log_param("min_samples_split", trained_model.min_samples_split)
            mlflow.log_param("min_samples_leaf", trained_model.min_samples_leaf)
            mlflow.log_param("random_state", trained_model.random_state)

            # Log accuracy as a metric in MLflow
            mlflow.log_metric("accuracy", accuracy)

            # Save the trained model inside MLflow as an artifact
            mlflow.sklearn.log_model(
                sk_model=trained_model,
                artifact_path="decision_tree_model"
            )

            # Save the model locally using joblib
            # This file can later be loaded by the API for predictions
            joblib.dump(trained_model, MODEL_FILE)

    else:
        # If MLflow is not available, the model will still be trained and saved
        trained_model = train_model(X, y)

        # Evaluate the model
        accuracy = evaluate_model(trained_model, X, y)

        # Inform the user that MLflow logging was skipped
        print("MLflow is not installed, so MLflow logging was skipped.")
        print("Model training and joblib saving will still work.")

        # Save the trained model locally
        joblib.dump(trained_model, MODEL_FILE)

    # Store the trained model in the global model variable
    # This allows the FastAPI predict endpoint to use it
    model = trained_model

    # Return the final accuracy
    return accuracy


def load_saved_model():
    """
    This function loads the already saved model from disk.

    In the viva, you can say:
    Instead of training the model every time, we save it once and load it later
    when the API starts.
    """

    # Find the path of the saved model file
    model_path = resolve_file_path(MODEL_FILE)

    try:
        # Load and return the saved model
        return joblib.load(model_path)

    except FileNotFoundError:
        # If model.joblib does not exist yet, return None
        return None

    except Exception:
        # If any other error occurs while loading, return None
        return None


# ============================================================
# FastAPI Application
# ============================================================

# Create a FastAPI application object
app = FastAPI()

# Load the saved model when the API starts
# If model.joblib does not exist, model will be None
model = load_saved_model()


@app.get("/")
def home():
    """
    This is the home endpoint.

    It is used to check whether the API is running successfully.

    In the browser, visiting:
    http://127.0.0.1:8000/

    will return a simple message.
    """

    return {"message": "ML Model API is running"}


@app.post("/predict")
def predict(data: dict):
    """
    This endpoint receives input features and returns a prediction.

    Expected JSON format:
        {
            "features": [age, income, hour, leak_feature]
        }

    In the viva, you can say:
    This API allows external users or applications to send data to the model
    and receive a prediction as a response.
    """

    # Check if the user has provided the required "features" key
    if "features" not in data:
        raise HTTPException(
            status_code=422,
            detail="Missing 'features' key. Expected: {'features': [age, income, hour, leak_feature]}"
        )

    # Check if the model was loaded successfully
    # If model.joblib does not exist, the API cannot make predictions
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run python lab11_starter.py first to create model.joblib."
        )

    # Extract features from the input JSON
    features = data["features"]

    # Validate that features are provided as a list
    if not isinstance(features, list):
        raise HTTPException(
            status_code=422,
            detail="'features' must be a list."
        )

    # Validate that exactly 4 features are provided
    # The model was trained with 4 input features
    if len(features) != 4:
        raise HTTPException(
            status_code=422,
            detail="Expected exactly 4 features: [age, income, hour, leak_feature]."
        )

    try:
        # Convert the input list into a NumPy array of float values
        # reshape(1, -1) converts it into a 2D format because sklearn expects input as rows and columns
        features_array = np.array(features, dtype=float).reshape(1, -1)

    except ValueError:
        # If conversion fails, it means the user provided non-numeric values
        raise HTTPException(
            status_code=422,
            detail="All features must be numeric."
        )

    # Some sklearn models remember the feature names used during training
    feature_names = getattr(model, "feature_names_in_", None)

    # If feature names are available, convert the input into a DataFrame with the same column names
    # This avoids warnings and keeps the input format consistent with training
    if feature_names is not None and len(feature_names) == features_array.shape[1]:
        input_data = pd.DataFrame(features_array, columns=feature_names)

    else:
        # If feature names are not available, use the NumPy array directly
        input_data = features_array

    # Use the trained model to predict the class
    result = model.predict(input_data)

    # Return the prediction as an integer in JSON format
    return {"prediction": int(result[0])}


# ============================================================
# Running Pipeline from Terminal
# ============================================================

# This block runs only when the file is executed directly from the terminal.
# It does not run when the file is imported by another file or by FastAPI.
if __name__ == "__main__":

    # Run the complete ML pipeline
    accuracy = run_pipeline()

    # Print confirmation message
    print("Model trained and saved successfully.")

    # Print training accuracy up to 4 decimal places
    print(f"Training accuracy: {accuracy:.4f}")

    # Check whether the model achieved the expected accuracy
    if accuracy >= expected_accuracy:
        print(f"Accuracy requirement met: {accuracy:.4f} >= {expected_accuracy}")
    else:
        print(f"Accuracy requirement not met: {accuracy:.4f} < {expected_accuracy}")