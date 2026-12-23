
import joblib
import pandas as pd

# 1. LOAD TRAINED MODEL

data = joblib.load("iphone18_model.pkl")

price_model = data["price_model"]
growth_rate = data["growth_rate"]

iphone18_2026_sales = data["iphone18_2026_sales"]
iphone18_months = data["iphone18_months"]

# 2. PREDICT 2027 LAUNCH PRICE

future_year = pd.DataFrame({
    "Year": [2027]
})

predicted_price = price_model.predict(future_year)[0]

predicted_price = max(0, round(predicted_price / 100) * 100)

# 3. ESTIMATE 2027 SALES

# Annualize the available Sep-Dec 2026 sales
# as a rough baseline. This is not a true
# full-year sales figure.

if iphone18_months == 0:
    raise ValueError("No iPhone 18 sales data available.")

baseline_sales = (
    iphone18_2026_sales / iphone18_months
) * 12

predicted_sales = baseline_sales * (1 + growth_rate)

predicted_sales = max(0, round(predicted_sales))

# 4. DISPLAY RESULTS

print("\n==========================================")
print("       APPLE iPHONE 18 - 2027")
print("          AI PREDICTION REPORT")
print("==========================================")

print("\nPREDICTED LAUNCH PRICE")
print("------------------------------------------")
print(f"Expected Launch Price: Rs. {predicted_price:,}")

print("\nPREDICTED SALES")
print("------------------------------------------")
print(f"2026 annualized baseline: {round(baseline_sales):,} units")
print(f"2027 predicted sales: {predicted_sales:,} units")

print("\nSALES GROWTH")
print("------------------------------------------")
print(f"Estimated Growth: {growth_rate * 100:.2f}%")

print(f"iPhone Model: iPhone 18")
print(f"Prediction Year: 2027")
print(f"Expected Price: Rs. {predicted_price:,}")
print(f"Expected Annual Sales: {predicted_sales:,}")
print(f"Expected Sales Growth: {growth_rate * 100:.2f}%")

print("\nNote: These are exploratory estimates,")
print("not verified Apple launch or sales figures.")
print("Sales baseline uses only Sep-Dec 2026 data.")

print("\nPrediction completed!")
