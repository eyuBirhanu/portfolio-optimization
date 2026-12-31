import numpy as np
import pandas as pd
import pytest

from src.backtester import Backtester
from src.metrics import forecast_errors
from src.portfolio_optimizer import PortfolioOptimizer


def test_errors_ignore_the_index():
    actual = pd.Series([100.0, 200.0], index=pd.to_datetime(['2025-01-01', '2025-01-02']))
    errors = forecast_errors(actual, pd.Series([110.0, 180.0]))
    assert errors['MAE'] == pytest.approx(15)
    assert errors['RMSE'] == pytest.approx(np.sqrt(250))
    assert errors['MAPE'] == pytest.approx(10)


@pytest.fixture
def prices():
    dates = pd.bdate_range('2025-01-01', periods=4)
    return pd.DataFrame({'SPY': [100, 110, 99, 99], 'TSLA': [100, 100, 150, 75]}, index=dates, dtype=float)


def test_backtest_returns_and_largest_fall(prices):
    # Weights in a different order from the columns must still match by name.
    result = Backtester(prices, {'TSLA': 1, 'SPY': 0}).run_backtest('2025-01-01', plot=False)
    assert result.loc['Portfolio', 'Total return'] == pytest.approx(-0.25)
    assert result.loc['Portfolio', 'Largest fall'] == pytest.approx(-0.5)
    assert result.loc['SPY', 'Total return'] == pytest.approx(-0.01)
    assert result.loc['SPY', 'Largest fall'] == pytest.approx(-0.1)


def test_backtest_counts_a_fall_on_the_first_day(prices):
    result = Backtester(prices.iloc[2:], {'TSLA': 1, 'SPY': 0}).run_backtest('2025-01-01', plot=False)
    assert result.loc['Portfolio', 'Largest fall'] == pytest.approx(-0.5)


def test_backtest_rejects_missing_assets(prices):
    with pytest.raises(ValueError):
        Backtester(prices, {'TSLA': 1})


def test_best_weights_are_valid_and_beat_equal_weights():
    rng = np.random.default_rng(0)
    returns = rng.normal([0.0008, 0.0004, 0.0001], [0.02, 0.01, 0.003], size=(1000, 3))
    prices = pd.DataFrame(100 * (1 + returns).cumprod(axis=0), columns=['TSLA', 'SPY', 'BND'])
    optimizer = PortfolioOptimizer(prices)
    weights = optimizer.optimize_sharpe_ratio()
    assert weights.sum() == pytest.approx(1)
    assert (weights >= -1e-9).all()
    assert optimizer.get_metrics(weights)[2] >= optimizer.get_metrics([1 / 3] * 3)[2]
