# Portfolio Optimization & Time Series Forecasting

**GMF Investments - Financial Analysis Project**

## Project Overview
This project aims to optimize portfolio management strategies by integrating Time Series Forecasting (ARIMA, LSTM) with Modern Portfolio Theory (MPT). The goal is to predict market trends for Tesla (TSLA) and construct an optimized portfolio using Vanguard Total Bond Market ETF (BND) and S&P 500 ETF (SPY) to minimize risk and maximize returns.

## Key Features
- **Data Pipeline:** Automated extraction of financial data using YFinance.
- **Exploratory Data Analysis:** Volatility analysis, trend visualization, and statistical stationarity testing (ADF Test).
- **Forecasting Models:** Implementation of ARIMA (Auto-Regressive Integrated Moving Average) for stock price prediction.
- **Portfolio Optimization:** (In Progress) Efficient Frontier generation and Sharpe Ratio maximization.

## Structure
- `data/`: Contains processed historical financial data.
- `notebooks/`: Jupyter notebooks for EDA and Modeling.
- `src/`: Source code for data loading and model classes.
- `scripts/`: Utility scripts.

## Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/eyuBirhanu/portfolio-optimization.git
   cd portfolio-optimization
   ```

2. Create a virtual environment (Optional but recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Data Pipeline
The project includes a dedicated loader to fetch historical financial data for **Tesla (TSLA)**, **Vanguard Total Bond Market ETF (BND)**, and **S&P 500 ETF (SPY)**.

Run the dataloader to download data from Yahoo Finance (Jan 2015 - Jan 2026):
```bash
python src/data_loader.py
```
*This will save the processed data to `data/processed/financial_data.csv`.*

### 2. Exploratory Data Analysis (EDA)
Open the Jupyter Notebook to explore volatility, trends, and perform statistical checks (e.g., ADF Test).
```bash
jupyter notebook notebooks/01_EDA_and_Preprocessing.ipynb
```

### 3. Forecasting Models
To run the ARIMA model specifically optimized for TSLA stock price prediction:
```bash
jupyter notebook notebooks/02_TS_Forecasting.ipynb
```
*This notebook covers train-test splitting, Auto-ARIMA training, and evaluation metrics (RMSE, MAPE).*
Contributors
Financial Analyst Team at GMF Investments


git commit -m "Interim Submission: Completed EDA, Stationarity tests, and implemented ARIMA model prototype"

# 4. Push to your main branch
git push origin main