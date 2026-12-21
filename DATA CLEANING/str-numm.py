import pandas as pd
import numpy as np

df = pd.read_excel(r"C:\Users\acer\Downloads\ORIGINAL_DATA.xlsx", sheet_name=1)

df['Month'] = pd.to_datetime(df['Month'])

numeric_cols = [
    'Apple India total units',
    'iPhone 12 series',
    'iPhone 13 series',
    'iPhone 14 series',
    'iPhone 15 series',
    'iPhone 16 series',
    'iPhone 17 series',
    'iPhone 18 Pro series',
    'Older/Other',
    'Check (sum)',
    'Average Selling Price (INR)',
    'Launch Price (INR)'
]

df[numeric_cols] = df[numeric_cols].apply(
    pd.to_numeric, errors='coerce'
)


'''Sometimes Excel stores numerical values as strings. 
Machine-learning algorithms generally require numerical input.'''