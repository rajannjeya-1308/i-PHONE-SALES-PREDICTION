
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer

# 1. LOAD DATASET

df = pd.read_excel("Cleaned_Data.xlsx")

df["Month"] = pd.to_datetime(df["Month"], errors="coerce")

df = df.dropna(subset=["Month", "Launch Price (INR)"])

# Remove forecast rows from training data
if "Basis" in df.columns:
    df = df[
        ~df["Basis"].astype(str).str.contains(
            "forecast", case=False, na=False
        )
    ]

# 2. PREPARE MODEL SALES COLUMNS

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
    col for col in sales_columns if col in df.columns
]

# Convert wide data into individual phone-model records
long_df = df.melt(
    id_vars=[
        "Month",
        "Launch Price (INR)",
        "Festival Season (Yes/No)"
    ],
    value_vars=available_columns,
    var_name="Phone Model",
    value_name="Units Sold"
)

long_df["Year"] = long_df["Month"].dt.year
long_df["Month_Number"] = long_df["Month"].dt.month

long_df["Units Sold"] = pd.to_numeric(
    long_df["Units Sold"], errors="coerce"
)

long_df["Launch Price (INR)"] = pd.to_numeric(
    long_df["Launch Price (INR)"], errors="coerce"
)

long_df = long_df.dropna(
    subset=["Units Sold", "Launch Price (INR)"]
)

long_df = long_df[long_df["Units Sold"] >= 0]

# 3. SELECT FEATURES AND TARGET

features = [
    "Phone Model",
    "Launch Price (INR)",
    "Year",
    "Month_Number",
    "Festival Season (Yes/No)"
]

X = long_df[features]
y = long_df["Units Sold"]

# 4. PREPROCESSING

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

# 5. RANDOM FOREST REGRESSION

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=300,
                random_state=42,
                min_samples_leaf=2
            )
        )
    ]
)

model.fit(X, y)

# 6. SAVE TRAINED MODEL

joblib.dump(
    {
        "model": model,
        "features": features,
        "phone_models": available_columns,
        "festival_by_month": (
            df.assign(
                Month_Number=df["Month"].dt.month
            )
            .groupby("Month_Number")[
                "Festival Season (Yes/No)"
            ]
            .agg(
                lambda x: x.mode().iloc[0]
                if not x.mode().empty else "No"
            )
            .to_dict()
        )
    },
    "iphone_model.pkl"
)

print("MODEL TRAINING COMPLETED")
print("Algorithm: Random Forest Regression")
print("Target: Monthly Phone Units Sold")
print("Saved Model: iphone_model.pkl")
print("Phone Models:", available_columns)
