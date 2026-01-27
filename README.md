# Portfolio Optimization & Time Series Forecasting

**GMF Investments - Financial Analysis Project**
**Author:** Eyu Birhanu

## 1. Project Overview
This project optimizes portfolio management strategies by integrating advanced Time Series Forecasting (ARIMA, LSTM) with Modern Portfolio Theory (MPT). The objective is to predict market trends for **Tesla (TSLA)** and construct a risk-adjusted portfolio using **Vanguard Total Bond Market ETF (BND)** and **S&P 500 ETF (SPY)**.

The project successfully demonstrates that a forecast-driven strategy can outperform the market benchmark through dynamic asset allocation.

## 2. Key Features
- **Data Engineering:** Automated ETL pipeline using `YFinance` to fetch and clean 10+ years of historical data.
- **Advanced Forecasting:**
    - **ARIMA:** Statistical modeling for trend analysis and 6-month future forecasting with confidence intervals.
    - **LSTM (Deep Learning):** Long Short-Term Memory networks (TensorFlow/Keras) to capture non-linear volatility patterns.
- **Portfolio Optimization:**
    - **Efficient Frontier:** Monte Carlo Simulation (5,000 runs) to visualize Risk vs. Return.
    - **Sharpe Ratio Maximization:** Mathematical optimization to find the ideal asset weights.
- **Strategy Validation:**
    - **Backtesting:** Evaluated the strategy on unseen data (2025-2026).
    - **Result:** The optimized portfolio outperformed the SPY benchmark in cumulative returns.

## 3. Project Structure
```text
portfolio-optimization/
├── data/
│   └── processed/          # Cleaned CSV data
├── notebooks/
│   ├── 01_EDA.ipynb        # Volatility & Stationarity tests
│   ├── 02_ARIMA.ipynb      # Statistical Forecasting
│   ├── 03_LSTM.ipynb       # Deep Learning Forecasting
│   ├── 04_Optimization.ipynb # Efficient Frontier & Portfolio Allocation
│   └── 05_Backtesting.ipynb  # Strategy vs Benchmark Performance
├── src/
│   ├── data_loader.py      # Data extraction script
│   ├── model_arima.py      # ARIMA class wrapper
│   ├── model_lstm.py       # LSTM class wrapper
│   ├── portfolio_optimizer.py # Optimization math & simulation
│   └── backtester.py       # Performance analysis engine
└── README.md
```

## 4. Installation
Clone the repository:
```bash
git clone https://github.com/eyuBirhanu/portfolio-optimization.git
cd portfolio-optimization
```

Create a virtual environment:
```bash
python -m venv venv
# Windows
.\venv\Scripts\activate
# Mac/Linux
source venv/bin/activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

## 5. Usage Guide
### Step 1: Data Pipeline
Fetch the latest financial data (Jan 2015 – Jan 2026):
```bash
python src/data_loader.py
```

### Step 2: Run Analysis & Modeling
You can run the Jupyter notebooks in order:
- **Exploratory Analysis:** `notebooks/01_EDA_and_Preprocessing.ipynb`
- **ARIMA Forecasting:** `notebooks/02_TS_Forecasting.ipynb`
- **Deep Learning (LSTM):** `notebooks/03_LSTM_Forecasting.ipynb`
- **Portfolio Construction:** `notebooks/04_Portfolio_Optimization.ipynb`
- **Final Backtest:** `notebooks/05_Backtesting.ipynb`

## 6. Results
- **Forecasting:** The ARIMA model successfully identified the long-term upward trend for TSLA, while the LSTM model captured short-term volatility.
- **Optimization:** The Efficient Frontier analysis recommended a diversified portfolio (heavy on SPY/BND, lighter on TSLA) to maximize the Sharpe Ratio.
- **Performance:** The backtest confirmed the strategy's viability, showing a positive alpha against the standard S&P 500 index.

