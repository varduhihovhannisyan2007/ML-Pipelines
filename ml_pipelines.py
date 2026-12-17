"""
Two reusable tabular machine-learning pipelines: classification and regression.

Requirements:
    pip install pandas scikit-learn joblib

Examples:
    python ml_pipelines.py \
        --classification-data customers.csv --classification-target churn \
        --regression-data homes.csv --regression-target sale_price

Each pipeline:
  - loads a CSV file
  - separates the target from input features
  - imputes missing values
  - scales numeric features and one-hot encodes categorical features
  - trains and evaluates a scikit-learn model
  - saves the fitted preprocessing + model pipeline with joblib

The classification and regression tasks may use different CSV files.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Create preprocessing steps based on numeric and categorical columns."""
    numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [
        column for column in X.columns if column not in numeric_features
    ]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )


def load_xy(csv_path: str | Path, target: str) -> tuple[pd.DataFrame, pd.Series]:
    """Load a CSV and return features and target, with basic validation."""
    data = pd.read_csv(csv_path)

    if target not in data.columns:
        raise ValueError(
            f"Target column {target!r} was not found in {csv_path}. "
            f"Available columns: {data.columns.tolist()}"
        )

    data = data.dropna(subset=[target])
    if data.empty:
        raise ValueError(f"No rows with a non-missing target in {csv_path}.")

    X = data.drop(columns=[target])
    y = data[target]

    if X.shape[1] == 0:
        raise ValueError("The dataset must contain at least one feature column.")

    return X, y


def run_classification(
    csv_path: str | Path,
    target: str,
    output_path: str | Path = "classification_model.joblib",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train, evaluate, and save a random-forest classification pipeline."""
    X, y = load_xy(csv_path, target)

    if y.nunique() < 2:
        raise ValueError("Classification requires at least two distinct target classes.")

    # Stratification preserves class proportions when each class has enough samples.
    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    model = Pipeline(
        steps=[
            ("preprocessing", build_preprocessor(X_train)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=random_state,
                    class_weight="balanced",
                    n_jobs=-1,
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions, zero_division=0)

    joblib.dump(model, output_path)

    print("\n=== CLASSIFICATION PIPELINE ===")
    print(f"Rows used: {len(X)} | Features: {X.shape[1]}")
    print(f"Accuracy: {accuracy:.4f}")
    print(report)
    print(f"Saved model: {output_path}")

    return {"model": model, "accuracy": accuracy, "report": report}


def run_regression(
    csv_path: str | Path,
    target: str,
    output_path: str | Path = "regression_model.joblib",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train, evaluate, and save a random-forest regression pipeline."""
    X, y = load_xy(csv_path, target)

    # A regression target must be numeric.
    y = pd.to_numeric(y, errors="raise")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    model = Pipeline(
        steps=[
            ("preprocessing", build_preprocessor(X_train)),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=300,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    joblib.dump(model, output_path)

    print("\n=== REGRESSION PIPELINE ===")
    print(f"Rows used: {len(X)} | Features: {X.shape[1]}")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R²:   {r2:.4f}")
    print(f"Saved model: {output_path}")

    return {"model": model, "mae": mae, "rmse": rmse, "r2": r2}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train two tabular ML pipelines: classification and regression."
    )
    parser.add_argument("--classification-data", required=True, help="Classification CSV path")
    parser.add_argument("--classification-target", required=True, help="Classification target column")
    parser.add_argument("--regression-data", required=True, help="Regression CSV path")
    parser.add_argument("--regression-target", required=True, help="Regression target column")
    parser.add_argument("--classification-output", default="classification_model.joblib")
    parser.add_argument("--regression-output", default="regression_model.joblib")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not 0.0 < args.test_size < 1.0:
        raise ValueError("--test-size must be between 0 and 1.")

    run_classification(
        csv_path=args.classification_data,
        target=args.classification_target,
        output_path=args.classification_output,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    run_regression(
        csv_path=args.regression_data,
        target=args.regression_target,
        output_path=args.regression_output,
        test_size=args.test_size,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
