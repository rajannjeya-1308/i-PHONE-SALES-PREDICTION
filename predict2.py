
import joblib
import pandas as pd

# 1. Load trained model
saved_data = joblib.load("iphone_model.pkl")

model = saved_data["model"]

price = float(input("\nEnter iPhone selling price (INR): "))

if price <= 0:
    print("Please enter a valid selling price.")
    raise SystemExit

# 3. Prepare input data
training_year = saved_data.get("training_year", 2026)

input_data = pd.DataFrame({
    "Phone Model": ["iPhone 17 series"] * 12,
    "Launch Price (INR)": [price] * 12,
    "Year": [training_year] * 12,
    "Month_Number": list(range(1, 13)),
    "Festival Season (Yes/No)": [
        saved_data["festival_by_month"].get(month, "No")
        for month in range(1, 13)
    ]
})

# 4. Predict monthly sales
monthly_predictions = model.predict(input_data)

# 5. Calculate annual selling units
annual_units = max(0, round(sum(monthly_predictions)))

print(f"Selling Price: ₹{price:,.2f}")
print(f"Predicted Annual Selling Units: {annual_units:,}")

print("\nPrediction completed successfully!")
