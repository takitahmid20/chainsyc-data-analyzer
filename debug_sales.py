import pandas as pd
import numpy as np

# Load data
df = pd.read_csv('data/raw/DataCoSupplyChainDataset.csv', encoding='latin1')
print(f"Initial rows: {len(df)}")
print(f"\nSales column stats:")
print(df['Sales'].describe())
print(f"\nSales data type: {df['Sales'].dtype}")
print(f"\nFirst 10 Sales values:")
print(df['Sales'].head(10))
print(f"\nNull values in Sales: {df['Sales'].isnull().sum()}")

# Check outlier bounds
Q1 = df['Sales'].quantile(0.25)
Q3 = df['Sales'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 3.0*IQR
upper_bound = Q3 + 3.0*IQR

print(f"\nQ1: {Q1}, Q3: {Q3}, IQR: {IQR}")
print(f"Lower bound: {lower_bound}, Upper bound: {upper_bound}")
print(f"Values below lower bound: {(df['Sales'] < lower_bound).sum()}")
print(f"Values above upper bound: {(df['Sales'] > upper_bound).sum()}")

# Apply filter
df_filtered = df[(df['Sales'] >= lower_bound) & (df['Sales'] <= upper_bound)]
print(f"\nRows after outlier removal: {len(df_filtered)}")
