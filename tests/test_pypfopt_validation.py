"""Validation croisée PyPortfolioOpt, hors ligne (B-015).

Remplace la comparaison de `notebooks/test2.py` (réseau, Yahoo) par des fixtures générées
par code : petits rendements synthétiques à graine fixe, aucune donnée réelle.

Deux familles de tests :
- toujours lancés : formes fermées (portefeuille tangent, variance minimale, Black-Litterman
  de He & Litterman) contre portfolio_lab ;
- avec PyPortfolioOpt (extra `[validation]`) : mêmes entrées dans les deux bibliothèques,
  sorties comparées. Sautés proprement si `pypfopt` n'est pas installé.

Conventions : PyPortfolioOpt travaille en annualisé (×252) ; portfolio_lab estime par
période, et `solve()` reçoit μ, Σ, rf ANNUALISÉS (invariant 1, docs/principes.md). Les poids ne
dépendent pas de l'échelle en théorie, mais en pratique CLARABEL s'arrête avant l'optimum
si Σ est par période (≈ 1e-5) : écart L1 ≈ 7.5e-4 sur min_variance, contre ≈ 1e-7 en
annualisé. Les comparaisons avec pypfopt se font donc en annualisé.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import portfolio_lab as pl

PPY = 252
RF = 0.02  # annuel
TICKERS = ["AAA", "BBB", "CCC", "DDD", "EEE"]  # noms fictifs
MCAPS = {"AAA": 300.0, "BBB": 250.0, "CCC": 150.0, "DDD": 200.0, "EEE": 100.0}
# Vues absolues annuelles ; "ZZZ" hors univers doit être ignorée par portfolio_lab.
VIEWS = {"CCC": 0.15, "AAA": 0.08, "EEE": 0.02, "ZZZ": 0.30}
DELTA = 2.5
TAU = 0.05
# Écart L1 toléré entre deux solveurs convexes sur les mêmes μ, Σ. [AVIS] 1e-4 : marge
# au-dessus de l'écart ≈ 1e-6 annoncé, qui dépend du solveur.
L1_TOL = 1e-4


def _cvxpy_available() -> bool:
    return pl.optimizers.cp is not None


needs_cvxpy = pytest.mark.skipif(not _cvxpy_available(), reason="cvxpy absent")


# --------------------------------------------------------------------------- #
#  Fixtures synthétiques                                                       #
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def returns() -> pd.DataFrame:
    """750 rendements journaliers, modèle à un facteur, graine fixe."""
    rng = np.random.default_rng(20261210)
    T = 750
    market = rng.normal(0.0004, 0.010, T)
    alpha = np.array([0.0004, 0.0002, 0.0001, 0.0000, -0.0006])
    beta = np.array([1.2, 1.0, 0.8, 0.6, 1.1])
    idio = rng.normal(0.0, 1.0, (T, 5)) * np.array([0.012, 0.010, 0.008, 0.006, 0.015])
    r = alpha + np.outer(market, beta) + idio
    index = pd.bdate_range("2020-01-01", periods=T)
    return pd.DataFrame(r, index=index, columns=TICKERS)


@pytest.fixture(scope="module")
def prices(returns) -> pd.DataFrame:
    """Prix reconstruits : pct_change() redonne `returns` (entrée native de pypfopt)."""
    first = pd.DataFrame(100.0, index=[returns.index[0] - pd.offsets.BDay(1)], columns=TICKERS)
    return pd.concat([first, 100.0 * (1.0 + returns).cumprod()])


@pytest.fixture(scope="module")
def mu_sigma_ann(returns) -> tuple[np.ndarray, np.ndarray]:
    """μ et Σ annualisés des données synthétiques (mêmes entrées pour les deux libs)."""
    mu = pl.SampleMean().estimate(returns) * PPY
    sigma = pl.EmpiricalCovariance().estimate(returns).values * PPY
    return mu, sigma


@pytest.fixture(scope="module")
def pypfopt():
    return pytest.importorskip("pypfopt")


def _closed_form_inputs() -> tuple[np.ndarray, np.ndarray]:
    """μ, Σ analytiques (corrélation constante 0,3) : tangent et variance minimale intérieurs."""
    vols = np.array([0.20, 0.25, 0.22, 0.18, 0.24])
    corr = np.full((5, 5), 0.3) + 0.7 * np.eye(5)
    sigma = np.outer(vols, vols) * corr
    mu = np.array([0.09, 0.11, 0.10, 0.08, 0.12])
    return mu, sigma


# --------------------------------------------------------------------------- #
#  Formes fermées (toujours lancés)                                            #
# --------------------------------------------------------------------------- #
def test_fixture_prices_give_back_returns(returns, prices) -> None:
    back = prices.pct_change(fill_method=None).dropna(how="all")
    np.testing.assert_allclose(back.values, returns.values, rtol=1e-10, atol=1e-15)
    assert list(back.index) == list(returns.index)


@needs_cvxpy
def test_tangency_portfolio_matches_closed_form() -> None:
    """Tangent intérieur : w ∝ Σ⁻¹(μ − rf), atteint par CVXPY long-only, en annuel et par période."""
    mu, sigma = _closed_form_inputs()
    raw = np.linalg.solve(sigma, mu - RF)
    assert (raw > 0).all()  # sinon la contrainte long-only mordrait : cas invalide
    expected = raw / raw.sum()

    for k in (1.0, PPY):  # invariance d'échelle : annuel ou par période
        w = pl.CVXPYOptimizer().solve(mu / k, sigma / k, objective="max_sharpe", rf=RF / k,
                                      long_only=True, w_max=1.0)
        assert np.abs(w - expected).sum() < L1_TOL
    w_lag = pl.AnalyticLagrangian().solve(mu, sigma, objective="max_sharpe", rf=RF)
    np.testing.assert_allclose(w_lag, expected, rtol=1e-12)


@needs_cvxpy
def test_min_variance_matches_closed_form() -> None:
    mu, sigma = _closed_form_inputs()
    raw = np.linalg.solve(sigma, np.ones(5))
    assert (raw > 0).all()
    expected = raw / raw.sum()
    w = pl.CVXPYOptimizer().solve(mu, sigma, objective="min_variance", long_only=True, w_max=1.0)
    assert np.abs(w - expected).sum() < L1_TOL


def _he_litterman_reference(returns: pd.DataFrame) -> np.ndarray:
    """Black-Litterman, forme « π + τΣPᵀ(PτΣPᵀ + Ω)⁻¹(q − Pπ) » (celle de pypfopt), annuelle."""
    sigma = returns.cov().values * PPY
    w_mkt = np.array([MCAPS[t] for t in TICKERS])
    w_mkt = w_mkt / w_mkt.sum()
    pi = DELTA * sigma @ w_mkt
    views = [t for t in VIEWS if t in TICKERS]
    P = np.zeros((len(views), len(TICKERS)))
    for k, t in enumerate(views):
        P[k, TICKERS.index(t)] = 1.0
    q = np.array([VIEWS[t] for t in views])
    omega = np.diag(np.diag(TAU * P @ sigma @ P.T))
    tsp = TAU * sigma @ P.T
    return pi + tsp @ np.linalg.solve(P @ tsp + omega, q - P @ pi)


def test_black_litterman_mean_matches_he_litterman(returns) -> None:
    est = pl.BlackLittermanMean(mcaps=MCAPS, views=VIEWS, delta=DELTA, tau=TAU,
                                periods_per_year=PPY)
    mu_bl = est.estimate(returns)  # par période
    np.testing.assert_allclose(mu_bl * PPY, _he_litterman_reference(returns), rtol=1e-9)


def test_black_litterman_mean_without_views_is_the_prior(returns) -> None:
    est = pl.BlackLittermanMean(mcaps=MCAPS, views={"ZZZ": 0.5}, delta=DELTA, tau=TAU,
                                periods_per_year=PPY)
    sigma = returns.cov().values * PPY
    w_mkt = np.array([MCAPS[t] for t in TICKERS])
    expected = DELTA * sigma @ (w_mkt / w_mkt.sum())
    np.testing.assert_allclose(est.estimate(returns) * PPY, expected, rtol=1e-12)


# --------------------------------------------------------------------------- #
#  PyPortfolioOpt (sautés sans l'extra [validation])                           #
# --------------------------------------------------------------------------- #
def test_pypfopt_sample_estimators_match(pypfopt, returns, prices) -> None:
    from pypfopt import expected_returns, risk_models

    mu_pf = expected_returns.mean_historical_return(prices, compounding=False)
    np.testing.assert_allclose(mu_pf[TICKERS].values,
                               pl.SampleMean().estimate(returns) * PPY, rtol=1e-9)

    s_pf = risk_models.sample_cov(prices)
    np.testing.assert_allclose(s_pf.loc[TICKERS, TICKERS].values,
                               pl.EmpiricalCovariance().estimate(returns).values * PPY,
                               rtol=1e-9)


def test_pypfopt_ledoit_wolf_matches(pypfopt, returns, prices) -> None:
    from pypfopt import risk_models

    s_pf = risk_models.CovarianceShrinkage(prices).ledoit_wolf()  # cible constant_variance
    np.testing.assert_allclose(s_pf.loc[TICKERS, TICKERS].values,
                               pl.LedoitWolfCovariance().estimate(returns).values * PPY,
                               rtol=1e-9)


def _pf_weights(raw) -> np.ndarray:
    return pd.Series(raw)[TICKERS].to_numpy(dtype=float)


@needs_cvxpy
@pytest.mark.parametrize("w_max", [1.0, 0.4])
def test_pypfopt_max_sharpe_same_weights(pypfopt, mu_sigma_ann, w_max) -> None:
    from pypfopt import EfficientFrontier

    mu, sigma = mu_sigma_ann
    ef = EfficientFrontier(pd.Series(mu, index=TICKERS),
                           pd.DataFrame(sigma, index=TICKERS, columns=TICKERS),
                           weight_bounds=(0, w_max))
    w_pf = _pf_weights(ef.max_sharpe(risk_free_rate=RF))
    w_pl = pl.CVXPYOptimizer().solve(mu, sigma, objective="max_sharpe",
                                     rf=RF, long_only=True, w_max=w_max)
    assert np.abs(w_pf - w_pl).sum() < L1_TOL


@needs_cvxpy
@pytest.mark.parametrize("w_max", [1.0, 0.4])
def test_synthetic_max_sharpe_hits_the_constraints(mu_sigma_ann, w_max) -> None:
    """Le cas comparé à pypfopt n'est pas trivial : une contrainte (w ≥ 0 ou w ≤ w_max) mord."""
    mu, sigma = mu_sigma_ann
    w = pl.CVXPYOptimizer().solve(mu, sigma, objective="max_sharpe",
                                  rf=RF, long_only=True, w_max=w_max)
    assert w.sum() == pytest.approx(1.0) and (w > -1e-8).all() and (w < w_max + 1e-8).all()
    assert (w < 1e-6).any()  # au moins un actif exclu par long-only
    if w_max < 1.0:
        assert (w > w_max - 1e-6).any()  # au moins un actif au plafond


@needs_cvxpy
def test_pypfopt_min_volatility_same_weights(pypfopt, mu_sigma_ann) -> None:
    from pypfopt import EfficientFrontier

    mu, sigma = mu_sigma_ann
    ef = EfficientFrontier(pd.Series(mu, index=TICKERS),
                           pd.DataFrame(sigma, index=TICKERS, columns=TICKERS))
    w_pf = _pf_weights(ef.min_volatility())
    w_pl = pl.CVXPYOptimizer().solve(mu, sigma, objective="min_variance",
                                     long_only=True, w_max=1.0)
    assert np.abs(w_pf - w_pl).sum() < L1_TOL


@needs_cvxpy
def test_pypfopt_min_volatility_same_weights_per_period(pypfopt, mu_sigma_ann) -> None:
    """B-038 : mêmes poids que PyPortfolioOpt (annualisé) avec μ, Σ PAR PÉRIODE en entrée.

    Avant B-038, CLARABEL s'arrêtait avant l'optimum à cette échelle (Σ ≈ 1e-5 : écart L1
    ≈ 7.5e-4) ; la normalisation interne de `solve()` rend l'écart négligeable.
    """
    from pypfopt import EfficientFrontier

    mu, sigma = mu_sigma_ann
    ef = EfficientFrontier(pd.Series(mu, index=TICKERS),
                           pd.DataFrame(sigma, index=TICKERS, columns=TICKERS))
    w_pf = _pf_weights(ef.min_volatility())
    w_pl = pl.CVXPYOptimizer().solve(mu / PPY, sigma / PPY, objective="min_variance",
                                     long_only=True, w_max=1.0)
    assert np.abs(w_pf - w_pl).sum() < L1_TOL


def test_pypfopt_black_litterman_same_posterior(pypfopt, returns, prices) -> None:
    """Même Σ (échantillon annualisée), même prior δΣw_mkt, mêmes vues, même τ, Ω de He-Litterman."""
    from pypfopt import BlackLittermanModel, black_litterman, risk_models

    s_pf = risk_models.sample_cov(prices)
    pi = black_litterman.market_implied_prior_returns(MCAPS, DELTA, s_pf, risk_free_rate=0.0)
    views = {t: v for t, v in VIEWS.items() if t in TICKERS}
    bl = BlackLittermanModel(s_pf, pi=pi, absolute_views=views, tau=TAU)  # omega=None : He-Litterman
    mu_pf = bl.bl_returns()[TICKERS].to_numpy(dtype=float)

    est = pl.BlackLittermanMean(mcaps=MCAPS, views=VIEWS, delta=DELTA, tau=TAU,
                                periods_per_year=PPY)
    np.testing.assert_allclose(mu_pf, est.estimate(returns) * PPY, rtol=1e-8)
