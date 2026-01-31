import yfinance as yf
import pandas as pd
import os

def download_data(tickers, start_date, end_date, output_path="data/raw"):
    if not os.path.exists(output_path):
        os.makedirs(output_path)
        
    for ticker in tickers:
        print(f"Descargando {ticker}...")
        df = yf.download(ticker, start=start_date, end=end_date, auto_adjust=False)
        
        if df.empty:
            print(f"Error: No se obtuvieron datos para {ticker}")
            continue
            
        df.index = pd.to_datetime(df.index).tz_localize(None)
        
        # Guardar sin el caracter especial ^ para evitar problemas de ruta
        safe_name = ticker.replace("^", "")
        df.to_csv(os.path.join(output_path, f"{safe_name}.csv"))
        print(f"Archivo guardado: {safe_name}.csv")