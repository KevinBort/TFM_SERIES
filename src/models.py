from arch import arch_model
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import numpy as np

class VolatilityModels:
    @staticmethod
    def run_garch(returns):
        """
        Ejecucion del modelo GARCH(1,1) como referencia econometrica.
        """
        # Se escala por 100 para mejorar la convergencia del optimizador
        model = arch_model(returns * 100, vol='Garch', p=1, q=1, dist='normal')
        model_fit = model.fit(disp='off')
        
        # Anualizacion de la volatilidad condicional
        cond_vol = (model_fit.conditional_volatility / 100) * np.sqrt(252)
        return cond_vol, model_fit

    @staticmethod
    def build_lstm(input_shape):
        """
        Definicion de la arquitectura Red Neuronal Recurrente (LSTM).
        """
        model = Sequential([
            LSTM(units=50, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            LSTM(units=50, return_sequences=False),
            Dropout(0.2),
            Dense(units=25),
            Dense(units=1)
        ])
        
        model.compile(optimizer='adam', loss='mean_squared_error')
        return model