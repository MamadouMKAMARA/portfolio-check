"""`portfolio_lab/metrics.py` : Sharpe arithmétique (B-033)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import portfolio_lab as pl


def test_sharpe_arithmetic_hand_computed() -> None:
    """r = [1 %, -1 %, 2 %, 0 %], 12 périodes/an, rf = 2 % :
    moyenne = 0,005 ; variance (ddof=1) = 5e-4 / 3 ;
    Sharpe = (0,005·12 − 0,02) / sqrt(5e-4/3 · 12) = 0,04 / sqrt(2e-3) ≈ 0,894427."""
    r = pd.Series([0.01, -0.01, 0.02, 0.0])
    got = pl.sharpe_arithmetic(r, 12, 0.02)
    assert got == pytest.approx(0.04 / np.sqrt(2e-3), rel=1e-12)
    assert got == pytest.approx(0.894427191, abs=1e-8)


def test_sharpe_arithmetic_rf_zero_is_mean_over_std_times_sqrt_ppy() -> None:
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.0005, 0.01, 500))
    expected = r.mean() / r.std(ddof=1) * np.sqrt(252)
    assert pl.sharpe_arithmetic(r, 252) == pytest.approx(expected, rel=1e-12)


def test_sharpe_arithmetic_constant_series_is_nan() -> None:
    """Volatilité nulle : Sharpe non défini (nan), comme dans `performance_summary`."""
    assert np.isnan(pl.sharpe_arithmetic(pd.Series([0.01] * 20), 252, 0.0))


def test_sharpe_arithmetic_ignores_nan_and_handles_empty() -> None:
    r = pd.Series([0.01, np.nan, -0.01, 0.02, 0.0])
    assert pl.sharpe_arithmetic(r, 12, 0.02) == pytest.approx(0.04 / np.sqrt(2e-3), rel=1e-12)
    assert np.isnan(pl.sharpe_arithmetic(pd.Series([], dtype=float), 12))
    assert np.isnan(pl.sharpe_arithmetic(pd.Series([0.01]), 12))   # 1 point : ddof=1 indéfini


def test_sharpe_arithmetic_differs_from_geometric_convention() -> None:
    """Le Sharpe du projet est (CAGR − rf)/vol : les deux conventions diffèrent (volatilité)."""
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0.001, 0.02, 400))
    cagr = (1 + r).prod() ** (252 / len(r)) - 1
    geo = (cagr - 0.0) / (r.std(ddof=1) * np.sqrt(252))
    assert pl.sharpe_arithmetic(r, 252) != pytest.approx(geo, rel=1e-6)

