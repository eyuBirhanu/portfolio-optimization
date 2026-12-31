import matplotlib.pyplot as plt
import pandas as pd


class Backtester:
    """Tests fixed portfolio weights, rebalanced daily, against holding SPY."""

    def __init__(self, data, weights):
        """
        data: DataFrame of asset prices, one column per asset
        weights: dictionary of weights, e.g. {'TSLA': 0.5, 'SPY': 0.5}
        """
        self.weights = pd.Series(weights, dtype=float)
        if set(self.weights.index) != set(data.columns):
            raise ValueError("weights must name exactly the assets in the data")
        self.daily_returns = data.pct_change().dropna()

    def run_backtest(self, start_date, plot=True):
        returns = self.daily_returns.loc[start_date:]
        growth = pd.DataFrame({
            'Portfolio': 1 + returns[self.weights.index].dot(self.weights),
            'SPY': 1 + returns['SPY'],
        }).cumprod()

        if plot:
            growth.plot(figsize=(12, 6), color=['green', 'gray'], style=['-', '--'])
            plt.title("Growth of $1: portfolio and SPY")
            plt.ylabel("Value ($)")
            plt.show()

        return pd.DataFrame({
            'Total return': growth.iloc[-1] - 1,
            'Largest fall': (growth / growth.cummax().clip(lower=1) - 1).min(),
        })
