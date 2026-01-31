import pandas as pd
import numpy as np
from features import scale_data

def test_scale_data():
    print("Testing scale_data function...")
    
    # Crear datos de prueba
    data = pd.DataFrame({
        'volatility': [0.1, 0.5, 0.2, 0.9, 0.3],
        'price': [100, 101, 102, 99, 98]
    })
    
    print("Original Data:")
    print(data)
    
    # Escalar datos
    scaled_data, scaler = scale_data(data)
    
    print("\nScaled Data (range 0-1):")
    print(scaled_data)
    
    # Verificar rango
    print(f"\nMin value: {scaled_data.min()}")
    print(f"Max value: {scaled_data.max()}")
    
    # Invertir escalado
    inverse_data = scaler.inverse_transform(scaled_data)
    print("\nInverse Transformed Data (should match original):")
    print(inverse_data)
    
    # Verificacion automatica
    assert scaled_data.min() >= 0
    assert scaled_data.max() <= 1
    np.testing.assert_array_almost_equal(data.values, inverse_data)
    
    print("\nTest passed successfully!")

if __name__ == "__main__":
    test_scale_data()
