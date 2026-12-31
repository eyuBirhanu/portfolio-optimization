import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib.pyplot as plt

class PortfolioOptimizer:
    def __init__(self, data, risk_free_rate=0.02):
        self.data = data
        self.returns = data.pct_change().dropna()
        self.mean_returns = self.returns.mean() * 252
        self.cov_matrix = self.returns.cov() * 252
        self.risk_free_rate = risk_free_rate

    def get_metrics(self, weights):
        weights = np.array(weights)
        ret = np.sum(self.mean_returns * weights)
        vol = np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights)))
        sharpe = (ret - self.risk_free_rate) / vol
        return ret, vol, sharpe

    def optimize_sharpe_ratio(self):
        num_assets = len(self.mean_returns)
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = tuple((0, 1) for _ in range(num_assets))
        init_guess = num_assets * [1. / num_assets,]
        
        def neg_sharpe(weights):
            return -self.get_metrics(weights)[2]

        result = minimize(neg_sharpe, init_guess, method='SLSQP', bounds=bounds, constraints=constraints)
        return result.x

    def plot_efficient_frontier(self, num_portfolios=5000):
        """Generates the Efficient Frontier plot using Monte Carlo Simulation"""
        results = np.zeros((3, num_portfolios))
        weights_record = []
        
        for i in range(num_portfolios):
            weights = np.random.random(len(self.mean_returns))
            weights /= np.sum(weights) # Normalize to 1
            weights_record.append(weights)
            
            p_ret, p_vol, p_sharpe = self.get_metrics(weights)
            results[0,i] = p_ret
            results[1,i] = p_vol
            results[2,i] = p_sharpe

        # Find the optimal point
        opt_weights = self.optimize_sharpe_ratio()
        opt_ret, opt_vol, opt_sharpe = self.get_metrics(opt_weights)

        # Plot
        plt.figure(figsize=(10, 6))
        plt.scatter(results[1,:], results[0,:], c=results[2,:], cmap='viridis', marker='o', s=10, alpha=0.3)
        plt.colorbar(label='Sharpe Ratio')
        plt.scatter(opt_vol, opt_ret, marker='*', color='red', s=200, label='Optimal Portfolio')
        
        plt.title('Efficient Frontier (Monte Carlo Simulation)')
        plt.xlabel('Volatility (Risk)')
        plt.ylabel('Expected Return')
        plt.legend()
        plt.show()
        
        return opt_weights
