"""Test de Jobson-Korkie corrigé par Memmel et écart de Sharpe minimal détectable."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import portfolio_lab as pl

T, RHO, SIGMA, PPY = 500, 0.7, 0.01, 252


def _pair(rng, sr1: float, sr2: float, t: int = T):
    """Deux séries gaussiennes corrélées dont les Sharpe par période sont connus."""
    cov = SIGMA**2 * np.array([[1, RHO], [RHO, 1]])
    x = rng.multivariate_normal([sr1 * SIGMA, sr2 * SIGMA], cov, size=t)
    return pd.Series(x[:, 0]), pd.Series(x[:, 1])


def test_memmel_se_matches_formula_by_hand() -> None:
    # SR1 = 0,06, SR2 = 0,04 par période, ρ = 0,5, T = 400
    se = pl.sharpe_gap_se(0.06, 0.04, 0.5, 400)
    expected = np.sqrt((2 - 2 * 0.5 + 0.5 * (0.0036 + 0.0016 - 2 * 0.06 * 0.04 * 0.25)) / 400)
    assert se == pytest.approx(expected, rel=1e-12)
    assert se == pytest.approx(0.0500, abs=1e-3)  # à la main : √(1 / 400) ≈ 0,05


def test_rejection_rate_is_alpha_under_null() -> None:
    rng = np.random.default_rng(12345)
    rejects = 0
    for _ in range(500):
        a, b = _pair(rng, 0.05, 0.05)
        rejects += pl.compare_sharpe(a, b, periods_per_year=PPY)["p_value"] < 0.05
    # 500 essais, α = 0,05 : écart-type 0,010 ; tolérance écrite [0,02 ; 0,08]
    assert 0.02 <= rejects / 500 <= 0.08


def test_power_at_the_minimum_detectable_gap_is_about_eighty_percent() -> None:
    rng = np.random.default_rng(777)
    se = pl.sharpe_gap_se(0.05, 0.05, RHO, T)
    mde = (1.959964 + 0.841621) * se  # écart par période, vrai, à α = 5 %, puissance 80 %
    rejects = 0
    for _ in range(500):
        a, b = _pair(rng, 0.05 + mde, 0.05)
        rejects += pl.compare_sharpe(a, b, periods_per_year=PPY)["p_value"] < 0.05
    assert 0.70 <= rejects / 500 <= 0.90  # 0,80 ± 5 écarts-types (0,018)


def test_compare_sharpe_output_is_readable_and_annualised() -> None:
    rng = np.random.default_rng(1)
    a, b = _pair(rng, 0.10, 0.02, t=250)
    out = pl.compare_sharpe(a, b, periods_per_year=PPY)
    assert {"gap", "se", "mde", "p_value", "can_conclude", "verdict"} <= set(out)
    assert out["gap"] == pytest.approx(
        (a.mean() / a.std(ddof=1) - b.mean() / b.std(ddof=1)) * np.sqrt(PPY))
    assert isinstance(out["verdict"], str) and "minimal détectable" in out["verdict"]
    small_a, small_b = _pair(rng, 0.05, 0.05, t=250)
    assert abs(pl.compare_sharpe(small_a, small_b, periods_per_year=PPY)["gap"]) < out["mde"]


def test_compare_sharpe_aligns_and_validates() -> None:
    a = pd.Series([0.01, -0.01, 0.02, 0.0, 0.01], index=range(5))
    with pytest.raises(ValueError, match="au moins 3"):
        pl.compare_sharpe(a.iloc[:2], a.iloc[:2], periods_per_year=252)
    with pytest.raises(ValueError, match="variance nulle"):
        pl.compare_sharpe(a, a * 0 + 0.001, periods_per_year=252)
