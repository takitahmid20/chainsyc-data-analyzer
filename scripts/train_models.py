import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error
import pickle
import time

def train_lightgbm_model(data_path):
    """Train LightGBM model for demand forecasting"""
    
    # Load data
    df = pd.read_csv(data_path)
    
    # Select features
    feature_cols = ['year', 'month', 'day', 'dayofweek', 'quarter', 'week',
                    'sales_lag_1', 'sales_lag_7', 'sales_lag_30',
                    'sales_rolling_mean_7', 'sales_rolling_std_7']
    
    # Encode categorical variables
    df['product_encoded'] = df['Product Name'].astype('category').cat.codes
    df['category_encoded'] = df['Category Name'].astype('category').cat.codes
    feature_cols.extend(['product_encoded', 'category_encoded'])
    
    X = df[feature_cols]
    y = df['Sales']
    
    # Train/test split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    
    # Record training time
    start_time = time.time()
    
    # Train LightGBM
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.9,
        'verbose': -1
    }
    
    train_data = lgb.Dataset(X_train, label=y_train)
    model = lgb.train(params, train_data, num_boost_round=100)
    
    training_time = time.time() - start_time
    
    # Predict
    start_inference = time.time()
    y_pred = model.predict(X_test)
    inference_time = (time.time() - start_inference) / len(X_test) * 1000  # ms per sample
    
    # Calculate metrics
    mape = mean_absolute_percentage_error(y_test, y_pred) * 100
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    # Save model
    with open('models/lightgbm_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    results = {
        'MAPE': mape,
        'RMSE': rmse,
        'training_time': training_time,
        'inference_time_ms': inference_time,
        'n_samples': len(X_test)
    }
    
    return results, model

if __name__ == "__main__":
    results, model = train_lightgbm_model('data/processed/cleaned_supply_chain.csv')
    print("LightGBM Results:")
    print(f"  MAPE: {results['MAPE']:.2f}%")
    print(f"  RMSE: {results['RMSE']:.2f}")
    print(f"  Training time: {results['training_time']:.2f}s")
    print(f"  Inference time: {results['inference_time_ms']:.2f}ms per sample")