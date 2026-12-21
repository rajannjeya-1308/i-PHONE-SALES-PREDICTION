import pandas as pd
import numpy as np

df = pd.read_excel(r"C:\Users\acer\Downloads\ORIGINAL_DATA.xlsx", sheet_name=1)

series_cols = [
    'iPhone 12 series',
    'iPhone 13 series',
    'iPhone 14 series',
    'iPhone 15 series',
    'iPhone 16 series',
    'iPhone 17 series',
    'iPhone 18 Pro series',
    'Older/Other'
]

df['Calculated Total'] = df[series_cols].sum(axis=1)

df['Difference'] = (
    df['Apple India total units'] -
    df['Calculated Total']
)

print(df[df['Difference'] != 0])