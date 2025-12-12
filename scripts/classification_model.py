import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from xgboost import XGBClassifier
import mlflow
import mlflow.sklearn
import joblib

def train_classification():

    # Load cleaned dataset
    df = pd.read_csv("../data/cleaned_real_estate.csv")

    # Features and Target
    X = df.drop(["Good_Investment", "Price_5Y"], axis=1)
    y = df["Good_Investment"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Model creation
    model = XGBClassifier(
        n_estimators=120,
        max_depth=5,
        learning_rate=0.1,
        eval_metric="logloss"
    )

    # MLflow tracking
    with mlflow.start_run(run_name="classification_model"):

        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds)

        # Log metrics
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)

        # Log model
        mlflow.sklearn.log_model(model, "classification_model")

        print("Accuracy:", acc)
        print("F1 Score:", f1)

        # SAVE MODEL (inside MLflow run)
        joblib.dump(model, "../models/classification_model.pkl")
        print("Classification model saved in ../models/ folder!")

    return model


if __name__ == "__main__":
    train_classification()
