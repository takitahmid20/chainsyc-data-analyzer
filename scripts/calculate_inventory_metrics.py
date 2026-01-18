import pandas as pd
import numpy as np

def calculate_inventory_metrics(df, predictions_df):
    """Calculate stockout and overstock rates"""
    
    # Merge actual and predicted
    df['predicted_demand'] = predictions_df['predicted']
    df['actual_demand'] = predictions_df['actual']
    
    # Simulate inventory levels (starting inventory = predicted demand)
    df['inventory_level'] = df['predicted_demand']
    
    # Calculate stockouts (when demand > inventory)
    df['stockout'] = (df['actual_demand'] > df['inventory_level']).astype(int)
    stockout_rate = (df['stockout'].sum() / len(df)) * 100
    
    # Calculate overstock (when inventory > demand + buffer)
    buffer = 0.1  # 10% buffer
    df['overstock'] = (df['inventory_level'] > df['actual_demand'] * (1 + buffer)).astype(int)
    overstock_rate = (df['overstock'].sum() / len(df)) * 100
    
    # Inventory turnover
    avg_inventory = df['inventory_level'].mean()
    total_sales = df['actual_demand'].sum()
    inventory_turnover = total_sales / avg_inventory if avg_inventory > 0 else 0
    
    return {
        'stockout_rate': stockout_rate,
        'overstock_rate': overstock_rate,
        'inventory_turnover': inventory_turnover
    }

if __name__ == "__main__":
    # Load processed data
    df = pd.read_csv('data/processed/cleaned_supply_chain.csv')
    
    # Example: Create sample predictions (replace with actual model predictions)
    predictions_df = pd.DataFrame({
        'predicted': df['Sales'],  # Using actual sales as placeholder
        'actual': df['Sales']
    })
    
    metrics = calculate_inventory_metrics(df.copy(), predictions_df)
    
    print("\n=== Inventory Metrics ===")
    print(f"Stockout Rate: {metrics['stockout_rate']:.2f}%")
    print(f"Overstock Rate: {metrics['overstock_rate']:.2f}%")
    print(f"Inventory Turnover: {metrics['inventory_turnover']:.2f}")
    print("\nNote: Currently using placeholder predictions. Replace with actual model predictions for accurate metrics.")
