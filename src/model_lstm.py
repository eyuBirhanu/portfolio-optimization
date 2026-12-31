import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input
from tensorflow.keras.optimizers import Adam

class LSTMModel:
    def __init__(self, data, look_back=60):
        """
        data: pandas Series (e.g., TSLA Close prices)
        look_back: How many past days to use to predict the next day
        """
        self.raw_data = data.values.reshape(-1, 1)
        self.look_back = look_back
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.model = None

    def create_sequences(self, dataset):
        X, y = [], []
        for i in range(self.look_back, len(dataset)):
            X.append(dataset[i-self.look_back:i, 0])
            y.append(dataset[i, 0])
        return np.array(X), np.array(y)

    def prepare_data(self, test_size=0.2):
        """Splits data into train/test sequences"""
        self.train_size = int(len(self.raw_data) * (1 - test_size))
        # Learn the price range from the training part only, so the model
        # gets no hint about later prices.
        self.scaler.fit(self.raw_data[:self.train_size])
        scaled = self.scaler.transform(self.raw_data)
        train_data = scaled[:self.train_size]
        test_data = scaled[self.train_size - self.look_back:]

        self.X_train, self.y_train = self.create_sequences(train_data)
        self.X_test, self.y_test = self.create_sequences(test_data)
        
        # Reshape for LSTM [samples, time steps, features]
        self.X_train = np.reshape(self.X_train, (self.X_train.shape[0], self.X_train.shape[1], 1))
        self.X_test = np.reshape(self.X_test, (self.X_test.shape[0], self.X_test.shape[1], 1))
        
        return self.X_train, self.y_train, self.X_test, self.y_test

    def build_model(self, units=50, learning_rate=0.001):
        """Builds the LSTM Architecture"""
        self.model = Sequential()
        # Input layer implicit in first LSTM layer
        self.model.add(Input(shape=(self.X_train.shape[1], 1)))
        self.model.add(LSTM(units=units, return_sequences=False))
        self.model.add(Dense(units=25))
        self.model.add(Dense(units=1)) # Prediction of next closing price
        
        self.model.compile(optimizer=Adam(learning_rate=learning_rate), loss='mean_squared_error')
        return self.model

    def train(self, epochs=20, batch_size=32):
        print("Training LSTM Model...")
        history = self.model.fit(
            self.X_train, self.y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_split=0.1,  # the last 10% of the training period
            verbose=0
        )
        return history

    def evaluate(self):
        """Generates predictions and inverse transforms them to real prices"""
        predictions = self.model.predict(self.X_test, verbose=0)
        predictions = self.scaler.inverse_transform(predictions)
        
        return predictions, self.raw_data[self.train_size:]

    def previous_day_prices(self):
        """The simplest forecast: tomorrow's price equals today's."""
        return self.raw_data[self.train_size - 1:-1]

    def plot_predictions(self, predictions, actuals):
        plt.figure(figsize=(14, 7))
        plt.plot(actuals, label='Actual Prices', color='blue')
        plt.plot(predictions, label='LSTM Predictions', color='red')
        plt.title('LSTM Model: Actual vs Predicted Prices')
        plt.xlabel('Time (Days in Test Set)')
        plt.ylabel('Price (USD)')
        plt.legend()
        plt.show()
