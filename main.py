from src.data_loader import download_data
from src.features import process_basic_features, prepare_supervised_data
import matplotlib.pyplot as plt

# 1. Configuración de parámetros
TICKER = "GSPC"  # S&P 500
START = "2015-01-01"
END = "2025-01-01"
WINDOW_SIZE = 30  # Miramos 30 días atrás

# 2. Pipeline de Datos
print("--- Iniciando Pipeline de Datos ---")
download_data([TICKER], START, END)
df = process_basic_features(TICKER)

# 3. Preparación de datos supervisados (X, y)
X_train, X_test, y_train, y_test, scaler = prepare_supervised_data(df, window_size=WINDOW_SIZE)

# 4. Reporte de Diagnóstico (Para evitar Data Leakage)
print("\n--- REPORTE DE DIAGNÓSTICO ---")
print(f"Forma de X_train (Ejemplos, Ventana, Características): {X_train.shape}")
print(f"Forma de X_test:  {X_test.shape}")
print(f"Rango de valores en y_train (Escalado): [{y_train.min():.2f}, {y_train.max():.2f}]")

# Verificación de integridad temporal
total_muestras = len(X_train) + len(X_test)
print(f"Integridad del Split: {len(X_train)} train + {len(X_test)} test = {total_muestras} muestras totales.")

# 5. Visualización del Target (Apartado 5.3 de la memoria)
plt.figure(figsize=(12, 5))
plt.plot(df.index[-len(y_test):], y_test, label="Test (Real)", color='blue')
plt.title(f"Volatilidad Realizada Escalada - Set de Prueba ({TICKER})")
plt.legend()
plt.show()