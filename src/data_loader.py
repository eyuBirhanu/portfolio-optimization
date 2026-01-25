import yfinance as yf
import pandas as pd
import os

class DataLoader:
    def __init__(self, tickers, start_date, end_date):
        self.tickers = tickers
        self.start_date = start_date
        self.end_date = end_date

    def fetch_data(self):
        """Fetches data from YFinance."""
        print(f"Fetching data for {self.tickers}...")
        data = yf.download(
            self.tickers, 
            start=self.start_date, 
            end=self.end_date,
            group_by='ticker',
            auto_adjust=True
        )
        return data

    def clean_data(self, df):
        """
        Cleans data: handles missing values and ensures correct types.
        Note: YFinance returns a MultiIndex. We need to flatten it or handle per ticker.
        """
        # Forward fill to handle missing trading days
        df.ffill(inplace=True)
        df.bfill(inplace=True)
        return df

    def save_data(self, df, path="data/processed/financial_data.csv"):
        """Saves processed data to CSV."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_csv(path)
        print(f"Data saved to {path}")

if __name__ == "__main__":
    # Test execution
    loader = DataLoader(['TSLA', 'BND', 'SPY'], '2015-01-01', '2026-01-15')
    raw_data = loader.fetch_data()
    clean_data = loader.clean_data(raw_data)
    loader.save_data(clean_data)