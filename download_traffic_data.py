import pandas as pd
import numpy as np

def create_immediate_dataset():
    """Create a realistic traffic dataset immediately"""
    # Create 7 days of traffic data (24 hours each)
    hours = list(range(24)) * 7
    days = [f'Day_{i+1}' for i in range(7) for _ in range(24)]
    
    # Realistic traffic patterns (morning/evening rush hours)
    data = {
        'day': days,
        'hour': hours,
        'north': [],
        'south': [], 
        'east': [],
        'west': []
    }
    
    # Base traffic pattern (vehicles per hour)
    base_pattern = {
        'north': [8, 6, 4, 2, 1, 3, 15, 35, 45, 40, 35, 30, 
                  25, 22, 28, 35, 42, 48, 40, 32, 25, 18, 12, 9],
        'south': [9, 7, 5, 3, 2, 4, 18, 38, 48, 42, 38, 32,
                  28, 25, 30, 38, 45, 52, 42, 35, 28, 20, 14, 10],
        'east': [7, 5, 3, 1, 1, 2, 12, 25, 35, 30, 25, 22,
                 18, 15, 20, 25, 32, 38, 30, 24, 18, 12, 9, 7],
        'west': [8, 6, 4, 2, 1, 3, 14, 28, 38, 32, 28, 24,
                 20, 17, 22, 28, 35, 42, 32, 26, 20, 14, 10, 8]
    }
    
    for day in range(7):
        for hour in range(24):
            for lane in ['north', 'south', 'east', 'west']:
                base_value = base_pattern[lane][hour]
                # Add weekend variation
                if day >= 5:  # Saturday and Sunday
                    value = int(base_value * 0.6)  # 40% reduction on weekends
                else:
                    value = base_value
                
                # Add some random variation
                value += np.random.randint(-3, 4)
                value = max(0, value)  # Ensure non-negative
                
                data[lane].append(value)
    
    df = pd.DataFrame(data)
    df.to_csv('traffic_data_ready.csv', index=False)
    print("✅ Dataset created: 'traffic_data_ready.csv'")
    print(f"📊 Dataset shape: {df.shape}")
    print("\n📈 Sample data:")
    print(df.head(10))
    
    return df

if __name__ == "__main__":
    create_immediate_dataset()