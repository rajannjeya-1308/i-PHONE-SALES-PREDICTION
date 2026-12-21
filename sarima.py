
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error

# 1. Load cleaned dataset
df = pd.read_excel(r"C:\Users\acer\Desktop\AI SALES\Cleaned_Data.xlsx")

# 2. Convert Month into datetime
df['Month'] = pd.to_datetime(df['Month'])

# 3. Exclude existing forecast records
df = df[~df['Basis'].str.contains(
    'Forecast', case=False, na=False
)]

# 4. Set Month as index
df = df.set_index('Month')

# 5. Select target variable
y = df['Average Selling Price (INR)'].asfreq('MS')

print(y.head())
print(y.tail())

# 6. Split training and testing data
train = y.iloc[:-12]
test = y.iloc[-12:]

# 7. Create SARIMA model
model = SARIMAX(
    train,
    order=(1, 1, 1),
    seasonal_order=(0, 1, 1, 12)
)

# 8. Train the model
model_fit = model.fit()

print(model_fit.summary())

# 9. Predict test values
prediction = model_fit.forecast(steps=12)

# 10. Evaluate model
mae = mean_absolute_error(test, prediction)
rmse = np.sqrt(mean_squared_error(test, prediction))

print("MAE:", mae)
print("RMSE:", rmse)

# 11. Plot actual vs predicted values
plt.figure(figsize=(12, 5))

plt.plot(train.index, train, label='Training Data')
plt.plot(test.index, test, label='Actual Price')
plt.plot(test.index, prediction, label='Predicted Price')

plt.xlabel("Month")
plt.ylabel("Average Selling Price (INR)")
plt.title("SARIMA - Actual vs Predicted Price")
plt.legend()
plt.grid()
plt.show()

# 12. Train final model using all historical data
final_model = SARIMAX(
    y,
    order=(1, 1, 1),
    seasonal_order=(0, 1, 1, 12)
)

final_fit = final_model.fit()

# 13. Forecast next 18 months
future = final_fit.forecast(steps=18)

print("\nFuture Monthly Price Predictions:")
print(future)

# 14. Calculate predicted annual average price for 2027
annual_2027 = future.iloc[6:18].mean()

print("\nPredicted Annual Average Selling Price for 2027:")
print(round(annual_2027, 2))

# 15. Save predictions
future.to_excel("SARIMA_Predictions.xlsx")

print("\nPredictions saved successfully!")
