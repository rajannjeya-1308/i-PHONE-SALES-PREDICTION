
import joblib
import pandas as pd

# 1. Load trained model
model = joblib.load('iphone_model.pkl')

# 2. Get user input
price = float(input("Enter iPhone launch price (INR): "))

# 3. Prepare input
input_data = pd.DataFrame({
    'Launch Price (INR)': [price]
})

# 4. Predict annual units sold
prediction = model.predict(input_data)

# 5. Display result
print("\nPredicted Annual Units Sold in India:",
      round(prediction[0]))
