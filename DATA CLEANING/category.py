import pandas as pd
import numpy as np

df = pd.read_excel(r"C:\Users\acer\Downloads\ORIGINAL_DATA.xlsx", sheet_name=1)

print(df['Festival Season (Yes/No)'].value_counts())

df['Festival Season (Yes/No)'] = (
    df['Festival Season (Yes/No)']
    .str.strip()
    .str.title()
)

df['Festival Season (Yes/No)'] = (
    df['Festival Season (Yes/No)'].map({
        'Yes': 1,
        'No': 0
    })
)

print(df['Festival Season (Yes/No)'].value_counts())