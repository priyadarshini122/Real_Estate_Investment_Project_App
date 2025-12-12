import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor
import numpy as np
import mlflow
import mlflow.sklearn
import joblib

def train_regression():

    df = pd.read_csv("../data/cleaned_real_estate.csv")

    # Features and Target
    X = df.drop(["Good_Investment", "Price_5Y"], axis=1)
    y = df["Price_5Y"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Create Model
    model = XGBRegressor(
        n_estimators=150,
        max_depth=6,
        learning_rate=0.07
    )

    # MLflow Run
    with mlflow.start_run(run_name="regression_model"):

        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)

        mlflow.log_metric("RMSE", rmse)
        mlflow.log_metric("R2", r2)

        mlflow.sklearn.log_model(model, "regression_model")

        print("RMSE:", rmse)
        print("R2:", r2)

        # SAVE MODEL HERE (INSIDE RUN)
        joblib.dump(model, "../models/regression_model.pkl")
        print("Regression model saved in ../models/ folder!")

    return model


if __name__ == "__main__":
    train_regression()
