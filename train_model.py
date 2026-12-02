"""
Train and evaluate the House Price Prediction model.
Run: python train_model.py
"""

from pathlib import Path
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "house_prices_sample.csv"
MODEL_DIR = BASE_DIR / "outputs"
MODEL_PATH = MODEL_DIR / "house_price_model.joblib"

NUMERIC_FEATURES = ["area_sqft", "bedrooms", "bathrooms", "age_years"]
CATEGORICAL_FEATURES = ["location"]
TARGET = "price_inr"


def main():
    data = pd.read_csv(DATA_PATH)
    required = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET]
    data = data.dropna(subset=[TARGET]).copy()

    for column in NUMERIC_FEATURES + [TARGET]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=NUMERIC_FEATURES + [TARGET])

    X = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = data[TARGET]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression()),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print("========== HOUSE PRICE MODEL EVALUATION ==========")
    print(f"Rows used       : {len(data)}")
    print(f"Training rows   : {len(X_train)}")
    print(f"Testing rows    : {len(X_test)}")
    print(f"Mean Abs Error  : Rs. {mae:,.2f}")
    print(f"Root Mean Sq Err: Rs. {rmse:,.2f}")
    print(f"R-squared       : {r2:.4f}")
    print(f"Saved model     : {MODEL_PATH}")
    print("===================================================")


if __name__ == "__main__":
    main()
