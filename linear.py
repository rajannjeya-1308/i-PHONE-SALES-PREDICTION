
import pandas as pd
import numpy as np
import joblib

from sklearn.linear_model import LinearRegression

# 1. LOAD DATA

df = pd.read_excel("Cleaned_Data.xlsx")

df["Month"] = pd.to_datetime(df["Month"])

# 2. PREPARE LAUNCH PRICE DATA

# Use yearly maximum launch price as the
# annual price reference in this dataset.

price_data = (
    df.groupby("Year")["Launch Price (INR)"]
    .max()
    .reset_index()
)

X_price = price_data[["Year"]]
y_price = price_data["Launch Price (INR)"]

price_model = LinearRegression()

price_model.fit(X_price, y_price)

sales_2025 = df.loc[
    df["Year"] == 2025,
    "iPhone 17 series"
].sum()

sales_2026 = df.loc[
    df["Year"] == 2026,
    "iPhone 17 series"
].sum()

if sales_2025 <= 0:
    raise ValueError("Insufficient iPhone 17 sales data.")

growth_rate = (sales_2026 - sales_2025) / sales_2025

iphone18_2026 = df.loc[
    df["Year"] == 2026,
    "iPhone 18 Pro series"
].sum()

# Dataset has only Sep-Dec 2026 forecast
iphone18_months = df.loc[
    (df["Year"] == 2026) &
    (df["iPhone 18 Pro series"] > 0),
    "Month"
].nunique()

saved_data = {
    "price_model": price_model,
    "growth_rate": growth_rate,
    "iphone18_2026_sales": iphone18_2026,
    "iphone18_months": iphone18_months,
    "price_data": price_data
}

joblib.dump(saved_data, "iphone18_model.pkl")

print("Algorithm: Linear Regression")
print("Price model: Trained")
print(f"iPhone 17 historical growth: {growth_rate * 100:.2f}%")
print(f"iPhone 18 available months: {iphone18_months}")

print("\nSaved: iphone18_model.pkl")
