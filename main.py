import matplotlib
matplotlib.use('Agg') # Backend no interactivo para Linux/Servidores
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error
import os

from src.data_loader import download_data
from src.features import process_basic_features, prepare_supervised_data
from src.models import VolatilityModels

# ==========================================
# CONFIGURACIÓN
# ==========================================
TICKER_SYMBOL = "^GSPC"
TICKER_NAME = "GSPC"
START_DATE = "2015-01-01"
END_DATE = "2025-01-01"
EPOCHS = 50
BATCH_SIZE = 32

print("--- INICIANDO PIPELINE DE ENTRENAMIENTO HÍBRIDO ---")

# 1. CARGA Y PREPARACIÓN
download_data([TICKER_SYMBOL], START_DATE, END_DATE)
df = process_basic_features(TICKER_NAME)

# 2. BENCHMARK ECONOMÉTRICO (GARCH)
print("\n[1/3] Ejecutando Benchmark GARCH(1,1)...")
garch_vol, garch_fit = VolatilityModels.run_garch(df['ret'])
df['garch_vol'] = garch_vol
print(garch_fit.summary())

# 3. PREPARACIÓN DE DATOS IA
print("\n[2/3] Entrenando Red Neuronal LSTM...")
X_train, X_test, y_train, y_test, scaler = prepare_supervised_data(df)

# Ajuste de dimensiones para LSTM [muestras, ventana, características]
# Aseguramos que X_train tenga la forma (N, 30, 1)
if len(X_train.shape) == 2:
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

# 4. CONSTRUCCIÓN Y ENTRENAMIENTO DEL MODELO
model = VolatilityModels.build_lstm(input_shape=(X_train.shape[1], 1))

# Callback: Early Stopping para evitar Overfitting
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss', 
    patience=10, 
    restore_best_weights=True,
    verbose=1
)

history = model.fit(
    X_train, y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=1
)

# 5. EVALUACIÓN Y COMPARATIVA
print("\n[3/3] Generando Predicciones y Métricas...")

# a) Predicción de la LSTM
preds_scaled = model.predict(X_test)
# b) Inversión del escalado (volver a volatilidad real)
preds_real = scaler.inverse_transform(preds_scaled)
y_test_real = scaler.inverse_transform(y_test.reshape(-1, 1))

# c) Alineación de fechas para el Test Set
# Los datos de test son los ÚLTIMOS 'len(y_test)' registros del df original
test_dates = df.index[-len(y_test):]
garch_test = df['garch_vol'].iloc[-len(y_test):].values

# 6. CÁLCULO DE ERRORES (MÉTRICAS)
# GARCH Metrics
mae_garch = mean_absolute_error(y_test_real, garch_test)
rmse_garch = np.sqrt(mean_squared_error(y_test_real, garch_test))

# LSTM Metrics
mae_lstm = mean_absolute_error(y_test_real, preds_real)
rmse_lstm = np.sqrt(mean_squared_error(y_test_real, preds_real))

print("\n" + "="*40)
print(f" RESULTADOS FINALES ({len(y_test)} días de prueba)")
print("="*40)
print(f"Modelo  | MAE    | RMSE")
print(f"--------|--------|--------")
print(f"GARCH   | {mae_garch:.4f} | {rmse_garch:.4f}")
print(f"LSTM    | {mae_lstm:.4f} | {rmse_lstm:.4f}")
print("="*40)

# 7. VISUALIZACIÓN COMPARATIVA
if not os.path.exists("outputs"): os.makedirs("outputs")

plt.figure(figsize=(14, 7))
plt.plot(test_dates, y_test_real, label='Volatilidad Real (Target)', color='skyblue', alpha=0.6)
plt.plot(test_dates, garch_test, label=f'GARCH (MAE: {mae_garch:.3f})', color='orange', linestyle='--')
plt.plot(test_dates, preds_real, label=f'LSTM (MAE: {mae_lstm:.3f})', color='darkblue', linewidth=1.5)

plt.title(f"Batalla de Modelos: GARCH vs LSTM - {TICKER_NAME}")
plt.xlabel("Fecha")
plt.ylabel("Volatilidad Anualizada")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("outputs/comparativa_modelos.png")
print("Gráfica guardada en: outputs/comparativa_modelos.png")

# Guardar historial de entrenamiento
plt.figure(figsize=(8, 4))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title("Curva de Aprendizaje LSTM")
plt.legend()
plt.savefig("outputs/training_loss.png")