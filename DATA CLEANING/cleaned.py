
import pandas as pd
import numpy as np

# Read Sheet 2
df = pd.read_excel(r"C:\Users\acer\Downloads\ORIGINAL_DATA.xlsx", sheet_name=1)

# 1. Convert Yes/No into 1/0
df['Festival Season (Yes/No)'] = (
    df['Festival Season (Yes/No)']
    .str.strip()
    .str.title()
    .map({'Yes': 1, 'No': 0})
)

# 2. Convert Month into datetime format
df['Month'] = pd.to_datetime(df['Month'])

# 3. Extract Year and Month as numerical columns
df['Year'] = df['Month'].dt.year
df['Month_Number'] = df['Month'].dt.month

# 4. Save the prepared dataset into a new Excel file
df.to_excel("Cleaned_Data.xlsx", index=False)

print(df.head())
print("Cleaned dataset saved successfully!")
