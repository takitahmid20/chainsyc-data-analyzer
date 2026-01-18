import time
import psutil
import numpy as np
from codecarbon import EmissionsTracker

def measure_model_energy(model_func, X_test, iterations=100):
    """Measure energy consumption during model inference"""
    
    # Initialize tracker
    tracker = EmissionsTracker()
    tracker.start()
    
    start_time = time.time()
    process = psutil.Process()
    initial_memory = process.memory_info().rss / 1024 / 1024  # MB
    
    # Run inference multiple times
    for _ in range(iterations):
        predictions = model_func(X_test)
    
    end_time = time.time()
    final_memory = process.memory_info().rss / 1024 / 1024  # MB
    
    # Stop tracker
    emissions = tracker.stop()
    
    results = {
        'total_time': end_time - start_time,
        'avg_time_ms': ((end_time - start_time) / iterations / len(X_test)) * 1000,
        'memory_mb': final_memory - initial_memory,
        'energy_kwh': emissions * 1000  # Convert to kWh
    }
    
    return results

if __name__ == "__main__":
    import pandas as pd
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split
    
    print("Loading data...")
    df = pd.read_csv('data/processed/cleaned_supply_chain.csv')
    
    # Prepare simple dataset for demonstration
    feature_cols = ['year', 'month', 'day', 'dayofweek', 'quarter', 'week', 
                    'sales_lag_1', 'sales_lag_7', 'sales_rolling_mean_7']
    X = df[feature_cols].fillna(0).head(1000)  # Use first 1000 rows for speed
    y = df['Sales'].head(1000)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"Training simple model for demo... (X_test shape: {X_test.shape})")
    model = RandomForestRegressor(n_estimators=10, random_state=42, max_depth=5)
    model.fit(X_train, y_train)
    
    # Create prediction function
    def predict_func(X):
        return model.predict(X)
    
    print("\nMeasuring energy consumption...")
    print("This will take a moment...\n")
    
    results = measure_model_energy(predict_func, X_test, iterations=50)
    
    print("=== Energy Consumption Metrics ===")
    print(f"Total Time: {results['total_time']:.3f} seconds")
    print(f"Avg Prediction Time: {results['avg_time_ms']:.4f} ms per sample")
    print(f"Memory Used: {results['memory_mb']:.2f} MB")
    print(f"Energy Consumed: {results['energy_kwh']:.6f} kWh")
    print("\nNote: This is a demonstration with a simple Random Forest model.")
    print("Use this script with your LightGBM/XGBoost models for actual comparison.")