import pandas as pd
import numpy as np

df = pd.read_excel(r"C:\Users\acer\Downloads\ORIGINAL_DATA.xlsx", sheet_name=1)

# Check missing values
print(df.isnull().sum())

#  Check duplicate records     
print(df.duplicated().sum())

# Also check whether the same month occurs more than once:
print(df['Month'].duplicated().sum())