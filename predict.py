
import joblib
import pandas as pd

# 1. LOAD TRAINED MODELS

saved_data = joblib.load("iphone_model.pkl")

model = saved_data["model"]

phone_models = saved_data["phone_models"]

festival_by_month = saved_data["festival_by_month"]

# 2. SELECT PREDICTION OPTION

print("     APPLE iPHONE AI PREDICTION")

print("\n1. Annual iPhone Sales Prediction")
print("2. iPhone 18 - 2027 Price and Sales Prediction")

choice = input("\nSelect option (1 or 2): ").strip()

# OPTION 1: ANNUAL SALES PREDICTION

if choice == "1":

    print("\nAvailable Phone Models:")

    for phone in phone_models:
        print("-", phone)

    phone_model = input(
        "\nEnter phone model exactly as shown: "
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
        print("Enter valid price and year.")
        raise SystemExit

    # CREATE 12 MONTHS OF INPUT DATA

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

    # PREDICT MONTHLY SALES

    monthly_predictions = model.predict(input_data)

    monthly_predictions = [
        max(0, value)
        for value in monthly_predictions
    ]

    # CALCULATE ANNUAL SALES

    annual_units = round(
        sum(monthly_predictions)
    )

    # DISPLAY RESULTS

    print("       SALES PREDICTION REPORT")

    print("Phone Model:", phone_model)

    print(f"Launch Price: Rs. {price:,.2f}")

    print("Prediction Year:", year)

    print("\nPredicted Monthly Sales:")

    for month, units in enumerate(
        monthly_predictions, start=1
    ):
        print(
            f"Month {month}: {round(units):,} units"
        )


    print("PREDICTED ANNUAL SELLING UNITS")

    print(f"{annual_units:,} units")


    print("\nPrediction completed successfully!")

# OPTION 2: iPHONE 18 - 2027 PREDICTION

elif choice == "2":

    iphone18_data = joblib.load("iphone18_model.pkl")

    price_model = iphone18_data["price_model"]

    growth_rate = iphone18_data["growth_rate"]

    iphone18_2026_sales = iphone18_data[
        "iphone18_2026_sales"
    ]

    iphone18_months = iphone18_data[
        "iphone18_months"
    ]

    if iphone18_months == 0:
        raise ValueError(
            "No iPhone 18 sales data available."
        )

    # PREDICT 2027 LAUNCH PRICE

    future_year = pd.DataFrame({
        "Year": [2027]
    })

    predicted_price = price_model.predict(
        future_year
    )[0]

    predicted_price = max(
        0,
        round(predicted_price / 100) * 100
    )

    # ESTIMATE 2027 SALES

    baseline_sales = (
        iphone18_2026_sales / iphone18_months
    ) * 12

    predicted_sales = baseline_sales * (
        1 + growth_rate
    )

    predicted_sales = max(
        0,
        round(predicted_sales)
    )

    # DISPLAY RESULTS

    print("\nPREDICTED LAUNCH PRICE")

    print(f"Rs. {predicted_price:,}")

    print("\n2026 ANNUALIZED BASELINE")

    print(f"{round(baseline_sales):,} units")

    print("\nPREDICTED 2027 SALES")

    print(f"{predicted_sales:,} units")

    print("\nESTIMATED SALES GROWTH")

    print(f"{growth_rate * 100:.2f}%")


    print("Prediction completed!")

    print("\nNote:")
    print("These are exploratory estimates.")
    print("The 2026 baseline uses available months")
    print("and annualizes them to 12 months.")
    print("It is not verified Apple sales data.")

else:

    print("Invalid selection. Choose 1 or 2.")
