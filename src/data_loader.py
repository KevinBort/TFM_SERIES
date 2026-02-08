import yfinance as yf
import pandas as pd
import os

def download_data(tickers, start_date, end_date, output_path="data/raw"):
    # Uso de os.makedirs para compatibilidad de rutas
    if not os.path.exists(output_path):
        os.makedirs(output_path)
        
    for ticker in tickers:
        print(f"Descargando {ticker}...")
        df = yf.download(ticker, start=start_date, end=end_date, auto_adjust=False)
        
        if df.empty:
            print(f"Error: No se obtuvieron datos para {ticker}")
            continue
            
        df.index = pd.to_datetime(df.index).tz_localize(None)
        # Limpieza del simbolo para el nombre del archivo
        safe_name = ticker.replace("^", "")
        file_save_path = os.path.join(output_path, f"{safe_name}.csv")
        df.to_csv(file_save_path)
        print(f"Archivo guardado en: {file_save_path}")