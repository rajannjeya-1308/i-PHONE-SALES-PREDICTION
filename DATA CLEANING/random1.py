
import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestRegressor

# 1. Load cleaned dataset
df = pd.read_excel(r"C:\Users\acer\Downloads\ORIGINAL_DATA.xlsx", sheet_name=1)

# 2. Exclude forecast records
df = df[~df['Basis'].str.contains(
    'Forecast', case=False, na=False
)]

# 3. Aggregate monthly data into annual data
# Convert Month into datetime
df['Month'] = pd.to_datetime(df['Month'])

# Extract Year directly
df['Year'] = df['Month'].dt.year

# Group monthly data into annual data
annual_df = df.groupby('Year').agg({
    'Apple India total units': 'sum',
    'Launch Price (INR)': 'mean'
}).reset_index()

print(annual_df)

# 4. Separate input and target
X = annual_df[['Launch Price (INR)']]

y = annual_df['Apple India total units']

# 5. Create Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# 6. Train model
model.fit(X, y)

# 7. Save trained model
joblib.dump(model, 'iphone_model.pkl')

print("Training completed!")
print("Model saved as iphone_model.pkl")

print("\nAnnual training data:")
print(annual_df)
