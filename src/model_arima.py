import pmdarima as pm
import pandas as pd  
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error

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

    def forecast_future(self, steps=180):
        """
        Forecasts 'steps' days into the unknown future.
        180 days ~ 6 months.
        """
        # Refit model on ALL data (Train + Test)
        print("Refitting model on full dataset for future prediction...")
        self.model = pm.auto_arima(self.data, seasonal=False, stepwise=True)
        
        future_forecast, conf_int = self.model.predict(n_periods=steps, return_conf_int=True)
        
        # Create a date index for the future
        last_date = self.data.index[-1]
        future_dates = pd.date_range(start=last_date, periods=steps + 1, freq='B')[1:]
        
        return future_dates, future_forecast, conf_int