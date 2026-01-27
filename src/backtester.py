import pandas as pd
import matplotlib.pyplot as plt

class Backtester:
    def __init__(self, data, weights):
        """
        data: DataFrame of asset prices
        weights: Dictionary or list of weights (e.g., {'TSLA': 0.5, ...})
        """
        self.data = data
        self.weights = weights
        self.daily_returns = data.pct_change().dropna()
    
    def run_backtest(self, start_date):
        # Slice data from start_date
        test_returns = self.daily_returns.loc[start_date:]
        
        # Calculate Portfolio Returns (Weighted Sum)
        # Assuming weights list matches columns order
        portfolio_ret = test_returns.dot(self.weights)
        
        # Calculate Benchmark (SPY)
        benchmark_ret = test_returns['SPY']
        
        # Cumulative Returns
        cum_portfolio = (1 + portfolio_ret).cumprod()
        cum_benchmark = (1 + benchmark_ret).cumprod()
        
        # Plot
        plt.figure(figsize=(12, 6))
        plt.plot(cum_portfolio, label='Optimized Strategy', color='green')
        plt.plot(cum_benchmark, label='Benchmark (SPY)', color='gray', linestyle='--')
        plt.title("Strategy vs. Benchmark Performance")
        plt.ylabel("Cumulative Return")
        plt.legend()
        plt.show()
        
        total_return = cum_portfolio.iloc[-1] - 1
        print(f"Total Return: {total_return*100:.2f}%")
        return total_return