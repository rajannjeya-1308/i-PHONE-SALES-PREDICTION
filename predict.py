
import joblib
import pandas as pd

# 1. LOAD TRAINED MODEL

saved_data = joblib.load("iphone_model.pkl")

model = saved_data["model"]
phone_models = saved_data["phone_models"]
festival_by_month = saved_data["festival_by_month"]

# 2. GET USER INPUT

print("\nAvailable Phone Models:")

for phone in phone_models:
    print("-", phone)

phone_model = input(
    "\nEnter phone model exactly as shown above: "
).strip()

if phone_model not in phone_models:
    print("Invalid phone model!")
    raise SystemExit

price = float(
    input("Enter phone launch price (INR): ")
)

year = int(
    input("Enter prediction year: ")
)

if price <= 0 or year < 2020:
    print("Enter a valid price and year.")
    raise SystemExit

# 3. CREATE 12 MONTHS OF INPUT DATA

input_data = pd.DataFrame({
    "Phone Model": [phone_model] * 12,
    "Launch Price (INR)": [price] * 12,
    "Year": [year] * 12,
    "Month_Number": list(range(1, 13)),
    "Festival Season (Yes/No)": [
        festival_by_month.get(month, "No")
        for month in range(1, 13)
    ]
})

# 4. PREDICT MONTHLY SALES

monthly_predictions = model.predict(input_data)

monthly_predictions = [
    max(0, value) for value in monthly_predictions
]

# 5. CALCULATE ANNUAL SALES

annual_units = round(sum(monthly_predictions))

print("Phone Model:", phone_model)
print("Launch Price: ₹{:,.2f}".format(price))
print("Prediction Year:", year)

print("\nPredicted Monthly Sales:")

for month, units in enumerate(monthly_predictions, start=1):
    print(f"Month {month}: {round(units):,} units")

print("PREDICTED ANNUAL SELLING UNITS:")
print(f"{annual_units:,} units")

# 6. SAVE RESULT

result = pd.DataFrame({
    "Phone Model": [phone_model],
    "Launch Price (INR)": [price],
    "Prediction Year": [year],
    "Predicted Annual Units": [annual_units]
})

result.to_excel(
    "iPhone_Sales_Prediction_Result.xlsx",
    index=False
)

print("\nPrediction saved successfully!")
