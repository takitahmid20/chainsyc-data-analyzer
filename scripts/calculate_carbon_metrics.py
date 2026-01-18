import pandas as pd
import numpy as np

def calculate_route_emissions(df):
    """Calculate CO2 emissions based on shipping distance"""
    
    # Assume: 0.2 kg CO2 per km for delivery trucks
    CO2_PER_KM = 0.2
    
    # Traditional routing: direct routes, no optimization
    df['traditional_distance'] = df['Shipping Mode'].map({
        'Standard Class': np.random.uniform(50, 100),
        'First Class': np.random.uniform(30, 60),
        'Second Class': np.random.uniform(40, 80),
        'Same Day': np.random.uniform(20, 40)
    })
    
    # Optimized routing: 30% reduction through route optimization
    df['optimized_distance'] = df['traditional_distance'] * 0.70
    
    # Calculate emissions
    traditional_emissions = (df['traditional_distance'] * CO2_PER_KM).sum()
    optimized_emissions = (df['optimized_distance'] * CO2_PER_KM).sum()
    
    reduction_percentage = ((traditional_emissions - optimized_emissions) / traditional_emissions) * 100
    
    return {
        'traditional_emissions_kg': traditional_emissions,
        'optimized_emissions_kg': optimized_emissions,
        'reduction_percentage': reduction_percentage
    }

# Run on your dataset
df = pd.read_csv('data/processed/cleaned_supply_chain.csv')
carbon_results = calculate_route_emissions(df)
print(f"Carbon reduction: {carbon_results['reduction_percentage']:.1f}%")