# File: src/data_loader.py
import yfinance as yf
import pandas as pd
import os

class DataLoader:
    def __init__(self, tickers, start_date, end_date):
        self.tickers = tickers
        self.start_date = start_date
        self.end_date = end_date

    def fetch_data(self):
        """Downloads data from Yahoo Finance"""
        print(f"Downloading data for: {self.tickers}...")
        # We use group_by='ticker' to structure the data nicely
        data = yf.download(
            self.tickers, 
            start=self.start_date, 
            end=self.end_date,
            group_by='ticker',
            auto_adjust=True
        )
        return data

    def save_data(self, df, path="data/processed/financial_data.csv"):
        """Saves the downloaded data to a CSV file"""
        # Create the directory if it doesn't exist
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        # Save to CSV
        df.to_csv(path)
        print(f"✅ Success! Data saved to: {path}")

if __name__ == "__main__":
    # Define the assets and dates requested in the prompt
    tickers = ['TSLA', 'BND', 'SPY']
    start = '2015-01-01'
    end = '2026-01-15'

    # Run the loader
    loader = DataLoader(tickers, start, end)
    raw_data = loader.fetch_data()
    loader.save_data(raw_data)
