import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler
import joblib

def process_basic_features(ticker_name, raw_path="data/raw", window=21):
    file_path = os.path.join(raw_path, f"{ticker_name}.csv")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Archivo no encontrado: {file_path}")
        
    df = pd.read_csv(file_path, index_col=0, parse_dates=True)
    
    # Asegurar que los datos sean numericos y eliminar nulos
    df['Close'] = pd.to_numeric(df['Close'], errors='coerce')
    df = df.dropna(subset=['Close'])
    
    # Calculo de retornos logaritmicos y volatilidad realizada
    df['ret'] = np.log(df['Close']).diff()
    df['rv'] = df['ret'].rolling(window=window).std() * np.sqrt(252)
    
    return df.dropna()

def prepare_supervised_data(df, window_size=30, test_size=0.2, output_path="outputs/models"):
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(df[['rv']].values)
    joblib.dump(scaler, os.path.join(output_path, "scaler.joblib"))
    
    X, y = [], []
    for i in range(window_size, len(scaled_data)):
        X.append(scaled_data[i-window_size:i, 0])
        y.append(scaled_data[i, 0])
    
    X, y = np.array(X), np.array(y)
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))
    
    split_idx = int(len(X) * (1 - test_size))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    return X_train, X_test, y_train, y_test, scaler