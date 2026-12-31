import numpy as np
import pandas as pd
import pytest

pytest.importorskip('tensorflow')
from src.model_lstm import LSTMModel  # noqa: E402


def test_training_never_sees_the_test_prices():
    prices = pd.Series(np.arange(1.0, 101.0))
    model = LSTMModel(prices, look_back=5)
    X_train, y_train, X_test, y_test = model.prepare_data(test_size=0.2)

    assert model.scaler.data_max_[0] == 80  # the highest training price, not 100
    assert y_train.max() == pytest.approx(1)
    assert len(y_test) == 20
    assert X_test[0, -1, 0] == pytest.approx(y_train[-1])
    assert model.previous_day_prices().ravel()[[0, -1]].tolist() == [80, 99]
