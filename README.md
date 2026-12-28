# Portfolio Optimization and Forecasting

Forecasts Tesla's share price with ARIMA and LSTM, then builds a portfolio of TSLA, SPY and BND with the best Sharpe ratio and tests it on unseen data.

Built during the 10 Academy AI & Data Engineering fellowship. A learning project, not investment advice.

## Results

| | |
|---|---|
| Weights from 2015–2024 data | 64% SPY, 36% TSLA, 0% BND |
| Backtest, Jan 2025 – Jan 2026 | +18.99% total return |

**Read this with care:** it covers one year, ignores trading costs, and uses fixed weights. More than a third is in one volatile stock, so it carries more risk than the index.

## Run it

```bash
git clone https://github.com/eyuBirhanu/portfolio-optimization.git
cd portfolio-optimization
pip install -r requirements.txt
python src/data_loader.py
```

Then open the notebooks in order:

1. `01_EDA_and_Preprocessing.ipynb`
2. `02_TS_Forecasting.ipynb`
3. `03_LSTM_Forecasting.ipynb`
4. `04_Portfolio_Optimization.ipynb`
5. `05_Backtesting.ipynb`
