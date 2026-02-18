import pandas as pd
import numpy as np
from typing import Optional
import math


def generate_pipeline_data(
    duration_minutes: int,
    leak: bool = False,
    leak_node: int = 2,
    leak_severity: float = 0.5,
    leak_start_minute: int = 60
) -> pd.DataFrame:
    """
    Generate simulated water pipeline data for 5 nodes.
    
    Args:
        duration_minutes: Total duration in minutes
        leak: Whether to inject a leak
        leak_node: Which node (0-4) has the leak
        leak_severity: Severity of leak (0.0-1.0)
        leak_start_minute: When leak starts
    
    Returns:
        DataFrame with columns: timestamp, node_0_pressure, node_1_pressure, ..., node_4_pressure
    """
    np.random.seed(42)  # For reproducible results
    
    # Generate timestamps
    timestamps = pd.date_range(
        start='2024-01-01 00:00:00',
        periods=duration_minutes,
        freq='1min'
    )
    
    data = []
    
    for i, timestamp in enumerate(timestamps):
        row = {'timestamp': timestamp}
        
        # Base pressure with daily variation
        base_pressure = 50 + 5 * math.sin(2 * math.pi * i / 1440)  # 1440 minutes = 24 hours
        
        for node in range(5):
            # Add Gaussian noise
            noise = np.random.normal(0, 0.5)
            pressure = base_pressure + noise
            
            # Apply leak effects if enabled and past leak start time
            if leak and i >= leak_start_minute:
                if node == leak_node:
                    # Sudden pressure drop at leak node
                    pressure -= leak_severity * 10
                elif node < leak_node:
                    # Flow increase before leak node causes slight pressure increase
                    pressure += leak_severity * 2
                else:
                    # Pressure decrease after leak node
                    pressure -= leak_severity * 3
            
            row[f'node_{node}_pressure'] = max(0, pressure)  # Ensure non-negative pressure
        
        data.append(row)
    
    df = pd.DataFrame(data)
    return df


def generate_training_data(duration_minutes: int = 1440) -> pd.DataFrame:
    """Generate normal (no-leak) training data."""
    return generate_pipeline_data(duration_minutes, leak=False)


def generate_test_data_with_leak(
    duration_minutes: int = 180,
    leak_node: int = 2,
    leak_severity: float = 0.5
) -> pd.DataFrame:
    """Generate test data with a leak injection."""
    return generate_pipeline_data(
        duration_minutes=duration_minutes,
        leak=True,
        leak_node=leak_node,
        leak_severity=leak_severity,
        leak_start_minute=60
    )


if __name__ == "__main__":
    # Test the simulator
    print("Generating sample data...")
    
    # Generate normal data
    normal_data = generate_pipeline_data(1440, leak=False)
    print(f"Normal data shape: {normal_data.shape}")
    print(normal_data.head())
    
    # Generate leak data
    leak_data = generate_pipeline_data(180, leak=True, leak_node=2, leak_severity=0.7)
    print(f"\nLeak data shape: {leak_data.shape}")
    print(leak_data.head(10))
