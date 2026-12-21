import pandas as pd
import numpy as np

df = pd.read_excel(r"C:\Users\acer\Downloads\ORIGINAL_DATA.xlsx", sheet_name=1)

Q1 = df['Average Selling Price (INR)'].quantile(0.25)
Q3 = df['Average Selling Price (INR)'].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

outliers = df[
    (df['Average Selling Price (INR)'] < lower) |
    (df['Average Selling Price (INR)'] > upper)
]

print(outliers)