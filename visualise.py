
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_excel("Cleaned_Data.xlsx")

df["Month"] = pd.to_datetime(df["Month"])

# Separate estimated and forecast data
df["Data Type"] = df["Basis"].apply(
    lambda x: "Forecast" if "Forecast" in str(x)
    else "Estimate"
)

# iPhone model columns
phone_columns = [
    "iPhone 12 series",
    "iPhone 13 series",
    "iPhone 14 series",
    "iPhone 15 series",
    "iPhone 16 series",
    "iPhone 17 series",
    "iPhone 18 Pro series",
    "Older/Other"
]

# ==========================================
# 2. ANNUAL SALES AGGREGATION
# ==========================================

annual_sales = (
    df.groupby("Year")["Apple India total units"]
    .sum()
    .reset_index()
)

# Annual model-wise sales
model_sales = (
    df.groupby("Year")[phone_columns]
    .sum()
)

# ==========================================
# 3. CREATE VISUALIZATION DASHBOARD
# ==========================================

sns.set_theme(style="whitegrid")

fig, axes = plt.subplots(2, 2, figsize=(16, 11))

fig.suptitle(
    "APPLE iPHONE SALES ANALYSIS - INDIA",
    fontsize=19,
    fontweight="bold"
)

# ==========================================
# GRAPH 1: ANNUAL TOTAL SALES
# ==========================================

axes[0, 0].bar(
    annual_sales["Year"].astype(str),
    annual_sales["Apple India total units"] / 1_000_000
)

axes[0, 0].set_title("Annual Total iPhone Sales")
axes[0, 0].set_xlabel("Year")
axes[0, 0].set_ylabel("Units Sold (Millions)")

for i, value in enumerate(
    annual_sales["Apple India total units"]
):
    axes[0, 0].text(
        i,
        value / 1_000_000,
        f"{value / 1_000_000:.2f}M",
        ha="center",
        va="bottom"
    )

# ==========================================
# GRAPH 2: MODEL-WISE SALES COMPARISON
# ==========================================

model_sales_millions = model_sales / 1_000_000

model_sales_millions.plot(
    kind="bar",
    stacked=True,
    ax=axes[0, 1]
)

axes[0, 1].set_title("iPhone Model-wise Annual Sales")
axes[0, 1].set_xlabel("Year")
axes[0, 1].set_ylabel("Units Sold (Millions)")
axes[0, 1].legend(
    title="iPhone Models",
    fontsize=7
)

# ==========================================
# GRAPH 3: PRICE VS SALES
# ==========================================

axes[1, 0].scatter(
    df["Average Selling Price (INR)"],
    df["Apple India total units"],
    alpha=0.7
)

axes[1, 0].set_title(
    "Average Selling Price vs Total Monthly Sales"
)

axes[1, 0].set_xlabel("Average Selling Price (INR)")
axes[1, 0].set_ylabel("Monthly Units Sold")

# ==========================================
# GRAPH 4: MONTHLY SALES TREND
# ==========================================

estimated = df[df["Data Type"] == "Estimate"]
forecast = df[df["Data Type"] == "Forecast"]

axes[1, 1].plot(
    estimated["Month"],
    estimated["Apple India total units"] / 1000,
    marker="o",
    label="Estimate"
)

axes[1, 1].plot(
    forecast["Month"],
    forecast["Apple India total units"] / 1000,
    marker="o",
    linestyle="--",
    label="Forecast"
)

axes[1, 1].set_title("Monthly iPhone Sales Trend")
axes[1, 1].set_xlabel("Month")
axes[1, 1].set_ylabel("Units Sold (Thousands)")
axes[1, 1].legend()

plt.tight_layout(rect=[0, 0, 1, 0.95])

plt.show()

# ==========================================
# 4. DISPLAY DATA SUMMARY
# ==========================================

print("\n========== SALES DATA SUMMARY ==========")

print("\nAnnual Total Sales:")
print(annual_sales.to_string(index=False))

print("\nModel-wise Annual Sales:")
print(model_sales.to_string())

print("\nAverage Selling Price:")
print(
    df.groupby("Year")["Average Selling Price (INR)"]
    .mean()
    .round(2)
)

print("\nVisualization completed successfully!")
