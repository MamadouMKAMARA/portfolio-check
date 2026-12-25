"""`portfolio_lab/estimators.py` (test_pipeline.py §2, §9 et §10, partie estimateurs)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import portfolio_lab as pl

COV_ESTIMATORS = {
    "empirique": lambda: pl.EmpiricalCovariance(),
    "rolling120": lambda: pl.RollingCovariance(120),
    "ewma0.94": lambda: pl.EWMACovariance(0.94),
    "ledoit-wolf": lambda: pl.LedoitWolfCovariance(),
    "oas": lambda: pl.OASCovariance(),
    "corr_const": lambda: pl.ConstantCorrelationCovariance(),
}


@pytest.mark.parametrize("name", list(COV_ESTIMATORS))
def test_covariance_psd_and_symmetric(name, rets) -> None:
    """§2 : chaque estimateur de Σ est PSD, symétrique, bien défini."""
    S = COV_ESTIMATORS[name]().estimate(rets).values
    ev = np.linalg.eigvalsh(S)
    assert S.shape == (rets.shape[1], rets.shape[1])
    assert ev.min() > -1e-10
    assert np.allclose(S, S.T)
    assert np.isfinite(ev.max() / max(ev.min(), 1e-12))


@pytest.mark.parametrize("name", ["sample", "james-stein"])
def test_mean_estimators_shape(name, rets) -> None:
    """§2 (moyennes) : forme (N,) et valeurs finies."""
    est = pl.SampleMean() if name == "sample" else pl.JamesSteinMean()
    mu = np.asarray(est.estimate(rets))
    assert mu.shape == (rets.shape[1],)
    assert np.isfinite(mu).all()


def test_ewma_mean(rets_full) -> None:
    """§9 : EWMA-Mean, forme (N,), différente de la moyenne simple."""
    win = rets_full.iloc[-252:]
    mu = pl.EWMAMean(0.94).estimate(win)
    assert mu.shape == (rets_full.shape[1],)
    assert not np.allclose(mu, win.mean().values)


def test_iewma_covariance(rets_full) -> None:
    """§9 : IEWMA PSD, symétrique, diag(corr) = 1."""
    S = pl.IEWMACovariance().estimate(rets_full.iloc[-252:]).values
    ev = np.linalg.eigvalsh(S)
    d = np.sqrt(np.diag(S))
    assert ev.min() > -1e-10
    assert np.allclose(S, S.T)
    assert np.allclose(np.diag(S / np.outer(d, d)), 1.0)


def test_rolling_mean(rets_full) -> None:
    """§10 : RollingMean = moyenne des `window` derniers jours."""
    win = rets_full.iloc[-252:]
    mu = pl.RollingMean(window=63).estimate(win)
    assert mu.shape == (rets_full.shape[1],)
    assert np.allclose(mu, win.iloc[-63:].mean().values)


def test_pca_factor_mean(rets_full) -> None:
    """§10 : PCAFactor forme (N,) ; avec n_factors = N, ≈ moyenne empirique."""
    win = rets_full.iloc[-252:]
    n = rets_full.shape[1]
    assert pl.PCAFactorMean(n_factors=3).estimate(win).shape == (n,)
    assert np.allclose(pl.PCAFactorMean(n_factors=n).estimate(win), win.mean().values, atol=1e-8)


# --------------------------------------------------------------------------- #
#  B-026 (F11) : Black-Litterman, capitalisation manquante visible            #
# --------------------------------------------------------------------------- #
def _bl_returns(seed: int = 7, T: int = 300, N: int = 4):
    import pandas as pd

    rng = np.random.default_rng(seed)
    tickers = ["AAA", "BBB", "CCC", "DDD"][:N]
    return pd.DataFrame(rng.normal(0.0004, 0.01, size=(T, N)), columns=tickers)


_BL_VIEWS = {"AAA": 0.10, "ZZZ": 0.05}   # "ZZZ" : vue hors univers, ignorée (pas une cap)
_BL_FULL = {"AAA": 3e9, "BBB": 2e9, "CCC": 1e9, "DDD": 5e8}


def _bl_reference(returns, mcaps, views, delta=2.5, tau=0.05, ppy=252):
    """Formule du code avant B-026 (repli 1.0 silencieux), recopiée pour la non-régression."""
    tickers = list(returns.columns)
    S = returns.cov().values * ppy
    m = np.array([mcaps.get(t, 1.0) for t in tickers], dtype=float)
    pi = delta * S @ (m / m.sum())
    vt = [t for t in views if t in tickers]
    P = np.zeros((len(vt), len(tickers)))
    q = np.zeros(len(vt))
    for k, t in enumerate(vt):
        P[k, tickers.index(t)] = 1.0
        q[k] = views[t]
    Om = tau * np.diag(np.diag(P @ S @ P.T))
    tSi = np.linalg.inv(tau * S)
    Oi = np.linalg.inv(Om)
    return np.linalg.solve(tSi + P.T @ Oi @ P, tSi @ pi + P.T @ Oi @ q) / ppy


def test_bl_missing_mcap_warns_with_ticker_name() -> None:
    r = _bl_returns()
    mcaps = {k: v for k, v in _BL_FULL.items() if k != "CCC"}
    with pytest.warns(UserWarning, match="CCC"):
        pl.BlackLittermanMean(mcaps, _BL_VIEWS).estimate(r)


def test_bl_no_warning_when_all_mcaps_present() -> None:
    import warnings

    r = _bl_returns()
    with warnings.catch_warnings():
        warnings.simplefilter("error")   # tout warning (y compris la vue "ZZZ") ferait échouer
        pl.BlackLittermanMean(_BL_FULL, _BL_VIEWS).estimate(r)


def test_bl_missing_mcap_raise() -> None:
    r = _bl_returns()
    mcaps = {k: v for k, v in _BL_FULL.items() if k not in ("BBB", "DDD")}
    with pytest.raises(ValueError, match="BBB.*DDD|DDD.*BBB"):
        pl.BlackLittermanMean(mcaps, _BL_VIEWS, missing_mcap="raise").estimate(r)


def test_bl_missing_mcap_median() -> None:
    r = _bl_returns()
    mcaps = {k: v for k, v in _BL_FULL.items() if k != "CCC"}
    median = float(np.median([3e9, 2e9, 5e8]))
    expected = _bl_reference(r, {**mcaps, "CCC": median}, _BL_VIEWS)
    got = pl.BlackLittermanMean(mcaps, _BL_VIEWS, missing_mcap="median").estimate(r)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=0)


def test_bl_warn_mode_results_unchanged() -> None:
    r = _bl_returns()
    mcaps = {k: v for k, v in _BL_FULL.items() if k != "CCC"}
    with pytest.warns(UserWarning):
        got = pl.BlackLittermanMean(mcaps, _BL_VIEWS).estimate(r)
    np.testing.assert_array_equal(got, _bl_reference(r, mcaps, _BL_VIEWS))
    np.testing.assert_array_equal(
        pl.BlackLittermanMean(_BL_FULL, _BL_VIEWS).estimate(r),
        _bl_reference(r, _BL_FULL, _BL_VIEWS),
    )


def test_bl_missing_mcap_invalid_mode() -> None:
    with pytest.raises(ValueError, match="missing_mcap"):
        pl.BlackLittermanMean(_BL_FULL, _BL_VIEWS, missing_mcap="zero")


# --------------------------------------------------------------------------- #
#  B-055 : IEWMA conforme à Johansson et al. 2023 (arXiv 2305.19484, §2.5)      #
# --------------------------------------------------------------------------- #
def _iewma_by_hand(X, h_vol, h_cor, clip, start):
    """Écriture littérale de l'article, sans rien partager avec le paquet."""
    T, N = X.shape
    b_vol, b_cor = 0.5 ** (1 / h_vol), 0.5 ** (1 / h_cor)

    def vol(t):                        # volatilité prévue pour t, avec r_0 … r_{t-1} seulement
        w = [b_vol ** (t - 1 - k) for k in range(t)]
        return np.sqrt([sum(w[k] * X[k, i] ** 2 for k in range(t)) / sum(w) for i in range(N)])

    R, total = np.zeros((N, N)), 0.0
    for t in range(start, T):
        z = np.clip(X[t] / vol(t), -clip, clip)
        R += b_cor ** (T - 1 - t) * np.outer(z, z)
        total += b_cor ** (T - 1 - t)
    R /= total
    d = np.sqrt(np.diag(R))
    return np.outer(vol(T), vol(T)) * R / np.outer(d, d)


def test_iewma_matches_the_paper(rets_full) -> None:
    window = rets_full.iloc[-90:, :4].copy()
    window.iloc[50, 1] = 0.30                               # choc : l'écrêtage doit agir
    want = _iewma_by_hand(window.to_numpy(), 63, 125, 4.2, 20)
    np.testing.assert_allclose(pl.IEWMACovariance().estimate(window).to_numpy(), want, rtol=1e-10)
    free = _iewma_by_hand(window.to_numpy(), 10, 21, np.inf, 20)
    got = pl.IEWMACovariance(vol_halflife=10, corr_halflife=21, clip=None).estimate(window)
    np.testing.assert_allclose(got.to_numpy(), free, rtol=1e-10)
    assert not np.allclose(want, _iewma_by_hand(window.to_numpy(), 63, 125, np.inf, 20))


def test_iewma_default_half_lives_volatility_faster_than_correlation() -> None:
    est = pl.IEWMACovariance()
    assert (est.vol_halflife, est.corr_halflife, est.clip) == (63.0, 125.0, 4.2)


def test_iewma_uses_a_volatility_per_day() -> None:
    """Corrélation qui change avec le régime de volatilité : une seule volatilité pour toute la
    fenêtre laisserait la période agitée dominer la corrélation."""
    rng = np.random.default_rng(0)
    common, a, b = rng.normal(size=(3, 400))
    calm = 0.005 * np.column_stack([a, b])                  # indépendants
    wild = 0.05 * np.column_stack([common, common + 0.1 * b])   # presque identiques
    X = pd.DataFrame(np.vstack([calm[:300], wild[300:350], calm[350:]]), columns=["A", "B"])

    def corr(S):
        return S.iloc[0, 1] / np.sqrt(S.iloc[0, 0] * S.iloc[1, 1])

    assert corr(pl.IEWMACovariance().estimate(X)) < 0.6 < corr(X.cov())


@pytest.mark.parametrize("rows", [3, 10, 30])
def test_iewma_short_or_flat_windows_stay_finite(rets_full, rows) -> None:
    window = rets_full.iloc[-rows:, :3].copy()
    window.iloc[: rows // 2, 0] = 0.0                       # titre sans mouvement au début
    S = pl.IEWMACovariance().estimate(window).to_numpy()
    assert np.isfinite(S).all() and np.linalg.eigvalsh(S).min() > -1e-12

