
import pandas as pd
import numpy as np
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. LOAD DATASET

df = pd.read_excel("Cleaned_Data.xlsx")

df["Month"] = pd.to_datetime(
    df["Month"], errors="coerce"
)

df = df.dropna(subset=["Month"])

df["Year"] = df["Month"].dt.year
df["Month_Number"] = df["Month"].dt.month

df["Launch Price (INR)"] = pd.to_numeric(
    df["Launch Price (INR)"], errors="coerce"
)

# 2. REMOVE FORECAST ROWS FOR MAIN MODEL

historical_df = df.copy()

if "Basis" in historical_df.columns:
    historical_df = historical_df[
        ~historical_df["Basis"].astype(str).str.contains(
            "forecast", case=False, na=False
        )
    ]

# 3. PREPARE SALES DATA

sales_columns = [
    "iPhone 12 series",
    "iPhone 13 series",
    "iPhone 14 series",
    "iPhone 15 series",
    "iPhone 16 series",
    "iPhone 17 series",
    "iPhone 18 Pro series"
]

available_columns = [
    col for col in sales_columns
    if col in historical_df.columns
]

if not available_columns:
    raise ValueError("No iPhone sales columns found.")

id_columns = [
    "Month",
    "Year",
    "Month_Number",
    "Launch Price (INR)",
    "Festival Season (Yes/No)"
]

long_df = historical_df.melt(
    id_vars=id_columns,
    value_vars=available_columns,
    var_name="Phone Model",
    value_name="Units Sold"
)

long_df["Units Sold"] = pd.to_numeric(
    long_df["Units Sold"], errors="coerce"
)

long_df = long_df.dropna(
    subset=["Units Sold", "Launch Price (INR)"]
)

long_df = long_df[
    (long_df["Units Sold"] >= 0) &
    (long_df["Launch Price (INR)"] > 0)
]

# 4. SELECT FEATURES AND TARGET

features = [
    "Phone Model",
    "Launch Price (INR)",
    "Year",
    "Month_Number",
    "Festival Season (Yes/No)"
]

X = long_df[features]
y = long_df["Units Sold"]

# 5. PREPROCESSING

categorical_features = [
    "Phone Model",
    "Festival Season (Yes/No)"
]

numeric_features = [
    "Launch Price (INR)",
    "Year",
    "Month_Number"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numeric",
            SimpleImputer(strategy="median"),
            numeric_features
        )
    ]
)

# 6. LINEAR REGRESSION MODEL

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ]
)

# 7. TRAIN AND TEST SPLIT
# CHRONOLOGICAL SPLIT


unique_months = sorted(
    long_df["Month"].unique()
)

split_index = int(len(unique_months) * 0.80)

if split_index <= 0 or split_index >= len(unique_months):
    raise ValueError("Insufficient months for model evaluation.")

train_months = unique_months[:split_index]
test_months = unique_months[split_index:]

train_df = long_df[
    long_df["Month"].isin(train_months)
]

test_df = long_df[
    long_df["Month"].isin(test_months)
]

X_train = train_df[features]
y_train = train_df["Units Sold"]

X_test = test_df[features]
y_test = test_df["Units Sold"]

# 8. MODEL TRAINING

model.fit(X_train, y_train)

# 9. MODEL EVALUATION

predictions = model.predict(X_test)

mae = mean_absolute_error(
    y_test, predictions
)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)

print("       MODEL EVALUATION")

print("Algorithm: Linear Regression")
print(f"Training Records: {len(X_train)}")
print(f"Testing Records: {len(X_test)}")

print(f"\nMAE  : {mae:,.2f}")
print(f"RMSE : {rmse:,.2f}")
print(f"R2   : {r2:.4f}")

# 10. TRAIN FINAL MODEL USING FULL DATA

model.fit(X, y)

# Festival month information

festival_by_month = (
    historical_df.groupby("Month_Number")[
        "Festival Season (Yes/No)"
    ]
    .agg(
        lambda x: x.mode().iloc[0]
        if not x.mode().empty else "No"
    )
    .to_dict()
)

# 11. SAVE MAIN SALES MODEL

joblib.dump(
    {
        "model": model,
        "features": features,
        "phone_models": available_columns,
        "festival_by_month": festival_by_month
    },
    "iphone_model.pkl"
)

print("\nMain sales model saved successfully!")

# 12. iPHONE 18 PRICE MODEL

price_data = (
    historical_df.groupby("Year")[
        "Launch Price (INR)"
    ]
    .max()
    .dropna()
    .reset_index()
)

if len(price_data) < 2:
    raise ValueError(
        "Insufficient yearly price data."
    )

X_price = price_data[["Year"]]
y_price = price_data["Launch Price (INR)"]

price_model = LinearRegression()

price_model.fit(X_price, y_price)

# 13. iPHONE 17 SALES GROWTH

sales_2025 = df.loc[
    df["Year"] == 2025,
    "iPhone 17 series"
].sum()

sales_2026 = df.loc[
    df["Year"] == 2026,
    "iPhone 17 series"
].sum()

if sales_2025 <= 0:
    raise ValueError(
        "Insufficient iPhone 17 sales data."
    )

growth_rate = (
    sales_2026 - sales_2025
) / sales_2025

# 14. iPHONE 18 SALES INFORMATION

iphone18_2026_sales = df.loc[
    df["Year"] == 2026,
    "iPhone 18 Pro series"
].sum()

iphone18_months = df.loc[
    (df["Year"] == 2026) &
    (df["iPhone 18 Pro series"] > 0),
    "Month"
].nunique()

# 15. SAVE iPHONE 18 MODEL

joblib.dump(
    {
        "price_model": price_model,
        "growth_rate": growth_rate,
        "iphone18_2026_sales": iphone18_2026_sales,
        "iphone18_months": iphone18_months,
        "price_data": price_data
    },
    "iphone18_model.pkl"
)

print("       TRAINING COMPLETED")

print("Algorithm: Linear Regression")
print("Target: Monthly Units Sold")

print(f"iPhone 17 Growth: {growth_rate * 100:.2f}%")
print(f"iPhone 18 Available Months: {iphone18_months}")

print("\nSaved Files:")
print("1. iphone_model.pkl")
print("2. iphone18_model.pkl")
