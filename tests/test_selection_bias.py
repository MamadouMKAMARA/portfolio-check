"""B-051 : Deflated Sharpe Ratio et PBO (portfolio_lab/selection_bias.py)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import portfolio_lab as pl

EULER = 0.5772156649015329


def test_expected_max_sharpe_matches_formula_by_hand() -> None:
    # SR0 = σ [(1−γ) Φ⁻¹(1−1/N) + γ Φ⁻¹(1−1/(N e))], N = 10, σ = 0,05
    n, sd = 10, 0.05
    expected = sd * ((1 - EULER) * norm.ppf(0.9) + EULER * norm.ppf(1 - 1 / (n * math.e)))
    assert pl.expected_max_sharpe(n, sd) == pytest.approx(expected, rel=1e-12)
    assert expected == pytest.approx(0.0787, abs=2e-4)  # à la main : 0,05 × (0,4228 × 1,2816 + 0,5772 × 1,79) ≈ 0,0787
    assert pl.expected_max_sharpe(1, sd) == 0.0


def test_dsr_from_moments_matches_formula() -> None:
    # SR̂ = 0,1 par période, T = 252, asymétrie −0,5, kurtosis 5, 10 essais, σ_SR = 0,05
    sr, t, skew, kurt, n, sd = 0.1, 252, -0.5, 5.0, 10, 0.05
    sr0 = pl.expected_max_sharpe(n, sd)
    z = (sr - sr0) * math.sqrt(t - 1) / math.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr**2)
    got = pl.deflated_sharpe_from_moments(sr, t, skew, kurt, n, sd)
    assert got == pytest.approx(norm.cdf(z), rel=1e-12)
    assert 0.5 < got < 1.0


def test_dsr_single_trial_is_probabilistic_sharpe_and_falls_with_trials() -> None:
    args = (0.1, 252, 0.0, 3.0)
    one = pl.deflated_sharpe_from_moments(*args, 1, 0.05)
    assert one == pytest.approx(norm.cdf(0.1 * math.sqrt(251) / math.sqrt(1 + 0.5 * 0.01)))
    many = pl.deflated_sharpe_from_moments(*args, 100, 0.05)
    assert many < one


def test_dsr_from_returns_uses_sample_moments() -> None:
    rng = np.random.default_rng(3)
    r = pd.Series(rng.normal(0.001, 0.01, 1000))
    out = pl.deflated_sharpe_ratio(r, n_trials=20, trial_sharpe_std=0.03)
    sr = r.mean() / r.std(ddof=1)
    assert out["sharpe_period"] == pytest.approx(sr)
    assert out["dsr"] == pytest.approx(pl.deflated_sharpe_from_moments(
        sr, 1000, r.skew(), r.kurtosis() + 3.0, 20, 0.03))


def _noise(seed: int, t: int = 1600, n: int = 20) -> pd.DataFrame:
    return pd.DataFrame(np.random.default_rng(seed).normal(0, 0.01, (t, n)))


def test_pbo_is_about_one_half_on_pure_noise() -> None:
    # Tolérance écrite : sur 40 graines fixes la moyenne du PBO vaut 0,54 (± 0,03 d'erreur-type) ;
    # on exige [0,40 ; 0,65]. Un PBO isolé varie de 0,21 à 0,90 : jamais le lire seul.
    vals = [pl.probability_of_backtest_overfitting(_noise(s), n_blocks=10)["pbo"]
            for s in range(40)]
    assert 0.40 <= float(np.mean(vals)) <= 0.65


def test_pbo_near_zero_when_one_strategy_truly_dominates() -> None:
    m = _noise(0)
    m[7] = m[7] + 0.01  # rendement moyen = 1 écart-type par jour : domine partout
    out = pl.probability_of_backtest_overfitting(m, n_blocks=10)
    assert out["pbo"] < 0.02
    assert out["n_combinations"] == 252


def test_pbo_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="pair"):
        pl.probability_of_backtest_overfitting(_noise(0), n_blocks=7)
    with pytest.raises(ValueError, match="au moins 2"):
        pl.probability_of_backtest_overfitting(_noise(0, n=1), n_blocks=10)


def test_run_report_add_overfitting(tmp_path) -> None:
    rep = pl.RunReport("t", results_dir=str(tmp_path))
    out = rep.add_overfitting(_noise(1), n_blocks=10)
    md = rep.to_markdown()
    assert "PBO" in md and "Deflated Sharpe" in md
    assert 0.0 <= out["pbo"] <= 1.0 and 0.0 <= out["dsr"] <= 1.0


def test_add_overfitting_uses_returns_in_excess_of_rf(tmp_path) -> None:
    m = _noise(2) + 0.0005  # rendement moyen > 0
    rf, ppy = 0.10, 252
    rep = pl.RunReport("t", results_dir=str(tmp_path))
    out = rep.add_overfitting(m, n_blocks=10, rf_annual=rf, periods_per_year=ppy)
    excess = m - rf / ppy
    best = (excess.mean() / excess.std(ddof=1)).max()
    assert out["sharpe_period"] == pytest.approx(best)
    assert out["sharpe_period"] < (m.mean() / m.std(ddof=1)).max()
    assert out["pbo"] == pl.probability_of_backtest_overfitting(excess, n_blocks=10)["pbo"]
