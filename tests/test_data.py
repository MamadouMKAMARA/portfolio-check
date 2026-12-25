"""`portfolio_lab/data.py` : prix synthétiques (test_pipeline.py §1)."""

from __future__ import annotations

import numpy as np


def test_synthetic_prices_shape_and_dates(prices, constituents) -> None:
    assert prices.shape == (1827, 40)
    assert str(prices.index[0].date()) == "2019-01-01"
    assert str(prices.index[-1].date()) == "2025-12-31"
    assert list(prices.columns) == list(constituents.index)
    assert np.isfinite(prices.values).all() and (prices.values > 0).all()
