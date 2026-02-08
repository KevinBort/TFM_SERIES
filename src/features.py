import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler
import joblib

def process_basic_features(ticker_name, raw_path="data/raw", window=21):
    file_path = os.path.join(raw_path, f"{ticker_name}.csv")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Archivo no encontrado: {file_path}")
        
    # Se especifica el formato de fecha para evitar advertencias de pandas
    df = pd.read_csv(file_path, index_col=0, parse_dates=True, date_format='%Y-%m-%d')
    
    df['Close'] = pd.to_numeric(df['Close'], errors='coerce')
    df = df.dropna(subset=['Close'])
    
    # r_t = ln(P_t) - ln(P_{t-1})
    df['ret'] = np.log(df['Close']).diff()
    # Volatilidad realizada anualizada
    df['rv'] = df['ret'].rolling(window=window).std() * np.sqrt(252)
    
    return df.dropna()

def prepare_supervised_data(df, window_size=30, test_size=0.2, output_path="outputs/models"):
    model_dir = os.path.join(os.getcwd(), output_path)
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(df[['rv']].values)
    
    # Guardado del escalador para uso futuro en backtesting
    scaler_path = os.path.join(model_dir, "scaler.joblib")
    joblib.dump(scaler, scaler_path)
    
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