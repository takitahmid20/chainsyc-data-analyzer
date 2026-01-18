import pandas as pd
import numpy as np
from datetime import datetime

def load_and_clean_data(filepath):
    """Load and clean the supply chain dataset"""
    
    # Load data
    df = pd.read_csv(filepath, encoding='latin1')
    
    # Convert dates
    df['order_date'] = pd.to_datetime(df['order date (DateOrders)'])
    df['shipping_date'] = pd.to_datetime(df['shipping date (DateOrders)'])
    
    # Handle missing values
    # For numerical columns: fill with median
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    for col in numerical_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())
    
    # For categorical columns: fill with mode
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].mode()[0])
    
    # Remove duplicates
    df = df.drop_duplicates()
    
    # Remove outliers (using IQR method) - more lenient with 3.0 multiplier
    Q1 = df['Sales'].quantile(0.25)
    Q3 = df['Sales'].quantile(0.75)
    IQR = Q3 - Q1
    df = df[(df['Sales'] >= Q1 - 3.0*IQR) & (df['Sales'] <= Q3 + 3.0*IQR)]
    
    return df

def create_features(df):
    """Create features for demand forecasting"""
    
    # Time-based features
    df['year'] = df['order_date'].dt.year
    df['month'] = df['order_date'].dt.month
    df['day'] = df['order_date'].dt.day
    df['dayofweek'] = df['order_date'].dt.dayofweek
    df['quarter'] = df['order_date'].dt.quarter
    df['week'] = df['order_date'].dt.isocalendar().week
    
    # Lag features (previous sales) - fill NaN with 0 instead of dropping
    df = df.sort_values('order_date')
    for product in df['Product Name'].unique():
        mask = df['Product Name'] == product
        df.loc[mask, 'sales_lag_1'] = df.loc[mask, 'Sales'].shift(1)
        df.loc[mask, 'sales_lag_7'] = df.loc[mask, 'Sales'].shift(7)
        df.loc[mask, 'sales_lag_30'] = df.loc[mask, 'Sales'].shift(30)
    
    # Rolling statistics
    df['sales_rolling_mean_7'] = df.groupby('Product Name')['Sales'].transform(
        lambda x: x.rolling(window=7, min_periods=1).mean()
    )
    df['sales_rolling_std_7'] = df.groupby('Product Name')['Sales'].transform(
        lambda x: x.rolling(window=7, min_periods=1).std()
    )
    
    # Fill NaN values in lag and rolling features with 0
    lag_cols = ['sales_lag_1', 'sales_lag_7', 'sales_lag_30', 'sales_rolling_std_7']
    for col in lag_cols:
        df[col] = df[col].fillna(0)
    
    return df

if __name__ == "__main__":
    # Process data
    df = load_and_clean_data('data/raw/DataCoSupplyChainDataset.csv')
    df = create_features(df)
    
    # Save processed data
    df.to_csv('data/processed/cleaned_supply_chain.csv', index=False)
    print(f"Processed {len(df)} records")
    print(f"Saved to data/processed/cleaned_supply_chain.csv")