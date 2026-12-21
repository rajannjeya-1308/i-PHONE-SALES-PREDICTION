import pandas as pd
import numpy as np

df = pd.read_excel(r"C:\Users\acer\Downloads\ORIGINAL_DATA.xlsx", sheet_name=1)

df['Year'] = df['Month'].dt.year
df['Month_Number'] = df['Month'].dt.month

# print(df['Year'])