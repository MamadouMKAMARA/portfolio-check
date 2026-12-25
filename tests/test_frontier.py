"""`portfolio_lab/frontier.py` : bornes de la grille de rendements cibles (B-027, F12)."""

from __future__ import annotations

import numpy as np
import pytest

import portfolio_lab as pl
from portfolio_lab.frontier import _target_grid


def _sigma(n: int = 4, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, n))
    return (A @ A.T / n + 0.05 * np.eye(n)) * 0.04


def test_all_negative_mu_frontier_nonempty_and_increasing() -> None:
    mu = np.array([-0.02, -0.04, -0.06, -0.08])
    vols, rets = pl.efficient_frontier(
        mu, _sigma(), pl.CVXPYOptimizer(), rf=0.0, long_only=True, n_points=15
    )
    assert len(rets) > 5
    assert (rets <= mu.max() + 1e-6).all()
    assert (np.diff(rets) > -1e-9).all()
    assert (np.diff(vols) > -1e-9).all()


def test_all_negative_mu_grid_stays_in_bounds() -> None:
    mu = np.array([-0.02, -0.04, -0.06])
    grid = _target_grid(mu, mu_lo=-0.05, long_only=True, n_points=10)
    assert grid[0] == pytest.approx(-0.05)
    assert grid[-1] < mu.max() and grid[-1] > -0.05
    # sans long-only : va de mu_lo vers le haut, jamais en arrière
    grid2 = _target_grid(mu, mu_lo=-0.05, long_only=False, n_points=10)
    assert grid2[-1] > grid2[0]
    assert (np.diff(grid2) > 0).all()


@pytest.mark.parametrize("long_only", [True, False])
def test_valid_cases_grid_identical_to_previous_formula(long_only) -> None:
    mu = np.array([0.04, 0.07, 0.10, 0.13])
    mu_lo = 0.06
    old = np.linspace(mu_lo, float(mu.max()) * (0.999 if long_only else 1.5), 25)
    np.testing.assert_array_equal(_target_grid(mu, mu_lo, long_only, 25), old)


def test_long_only_fallback_formula() -> None:
    mu = np.array([0.04, 0.10])
    # mu_lo >= 0.999 * max : la formule actuelle est invalide
    mu_lo = 0.0999
    grid = _target_grid(mu, mu_lo, True, 5)
    assert grid[-1] == pytest.approx(0.10 - 1e-3 * (0.10 - mu_lo))
    assert grid[-1] <= 0.10


def test_degenerate_frontier_raises() -> None:
    mu = np.array([0.05, 0.05, 0.05])
    with pytest.raises(ValueError, match="dégénérée"):
        _target_grid(mu, mu_lo=0.05, long_only=True, n_points=5)
    with pytest.raises(ValueError, match="dégénérée"):
        _target_grid(mu, mu_lo=0.06, long_only=True, n_points=5)
