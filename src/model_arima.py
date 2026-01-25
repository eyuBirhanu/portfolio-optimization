# File: src/model_arima.py
import pmdarima as pm
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import matplotlib.pyplot as plt

class ArimaModel:
    def __init__(self, data):
        """
        data: pandas Series of the asset (e.g., TSLA Close)
        """
        self.data = data
        self.model = None
        self.train = None
        self.test = None

    def split_data(self, test_size=0.2):
        split_idx = int(len(self.data) * (1 - test_size))
        self.train = self.data.iloc[:split_idx]
        self.test = self.data.iloc[split_idx:]
        print(f"Training samples: {len(self.train)}, Testing samples: {len(self.test)}")

    def train_model(self, seasonal=False, m=1):
        """
        Uses Auto-ARIMA to find best parameters.
        """
        print("Finding optimal ARIMA parameters...")
        self.model = pm.auto_arima(
            self.train,
            seasonal=seasonal,
            m=m,
            stepwise=True,
            suppress_warnings=True,
            trace=True
        )
        print(self.model.summary())

    def evaluate(self):
        forecast, conf_int = self.model.predict(n_periods=len(self.test), return_conf_int=True)
        
        mae = mean_absolute_error(self.test, forecast)
        rmse = np.sqrt(mean_squared_error(self.test, forecast))
        mape = np.mean(np.abs(forecast - self.test) / np.abs(self.test)) * 100

        print(f"MAE: {mae:.2f}")
        print(f"RMSE: {rmse:.2f}")
        print(f"MAPE: {mape:.2f}%")
        
        return forecast, conf_int, mae, rmse, mape

    def plot_forecast(self, forecast, conf_int):
        plt.figure(figsize=(12,6))
        plt.plot(self.train.index, self.train, label='Train')
        plt.plot(self.test.index, self.test, label='Test')
        plt.plot(self.test.index, forecast, label='Forecast', color='green')
        plt.fill_between(self.test.index, conf_int[:, 0], conf_int[:, 1], color='green', alpha=0.1)
        plt.legend()
        plt.title("ARIMA Forecast vs Actual")
        plt.show()