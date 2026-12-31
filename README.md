# Portfolio Optimization and Forecasting

Two questions, tested on data the models had not seen:

1. **Can a model predict Tesla's share price?** Not here. An LSTM neural network did worse than guessing "same price as yesterday".
2. **Can an optimized mix of Tesla, the S&P 500 and bonds beat the S&P 500?** Not in this test. It earned about the same, with much more risk.

Built during the 10 Academy AI & Data Engineering fellowship. A learning project, not investment advice.

## Backtest: January 2025 to January 2026

![Growth of one dollar: the portfolio falls much further than SPY in April 2025 and ends at almost the same value](docs/backtest.png)

| | Total return | Largest fall |
|---|---|---|
| Optimized portfolio | +18.99% | −29.3% |
| S&P 500 only (SPY) | **+19.18%** | **−18.8%** |

The portfolio had the best Sharpe ratio (return for the risk taken) on 2015–2024 data: 64% SPY, 36% TSLA and 0% BND. *Largest fall* is the biggest drop from a high point.

## Forecasting Tesla, October 2023 to January 2026

Predicting the next day's closing price:

| | Average error | Error in % |
|---|---|---|
| Same price as yesterday | **$8.08** | **2.8%** |
| LSTM (average of 3 runs) | $10.31 | 3.7% |

Automatic ARIMA selection came to the same conclusion. It chose the model that predicts no change at all, and its forecast for the whole period was off by 28% on average.

## Limits

- The backtest covers one year. A different year could give a different winner.
- It ignores trading costs and assumes the weights are reset every day.
- The LSTM sees only past closing prices, and its settings were not tuned.

## Run it

Use Python 3.12.

```bash
git clone https://github.com/eyuBirhanu/portfolio-optimization.git
cd portfolio-optimization
pip install -r requirements.txt
python src/data_loader.py     # downloads the prices from Yahoo Finance
python -m pytest              # tests
```

Then open the notebooks in order:

| Notebook | What it does |
|---|---|
| `01_EDA_and_Preprocessing` | Explores prices, returns and risk |
| `02_TS_Forecasting` | Forecasts Tesla with ARIMA |
| `03_LSTM_Forecasting` | Compares the LSTM with the simplest guess |
| `04_Portfolio_Optimization` | Finds the mix with the best Sharpe ratio |
| `05_Backtesting` | Tests that mix on the following year |
