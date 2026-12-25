"""`portfolio_lab/cov_eval.py` (test_pipeline.py §9, partie évaluation de Σ)."""

from __future__ import annotations

import numpy as np
import pytest

import portfolio_lab as pl

COLUMNS = ["loglik", "rmse_cov", "mae_cov", "frobenius", "vol_abs_err", "condition_number"]


@pytest.fixture(scope="module")
def ev_df(rets_full):
    return pl.rolling_cov_eval(rets_full, pl.LedoitWolfCovariance(), window=252, step=21)


def test_gaussian_loglik_prefers_realized(rets_full) -> None:
    """La Σ réalisée bat une cible plate (test in-sample du critère)."""
    win = rets_full.iloc[-252:]
    s_real = pl.realized_covariance(win)
    ll_true = pl.gaussian_loglik(win, s_real)
    ll_flat = pl.gaussian_loglik(win, np.eye(win.shape[1]) * float(np.diag(s_real).mean()))
    assert np.isfinite(ll_true) and ll_true > ll_flat


def test_rolling_cov_eval_columns(ev_df) -> None:
    for col in COLUMNS:
        assert col in ev_df.columns, col
    assert len(ev_df) > 0
    assert (ev_df["condition_number"] > 1).all()


def test_cov_eval_summary_and_regime_split(rets_full, ev_df) -> None:
    """Ledoit-Wolf mieux conditionné que l'empirique ; regime_split donne les 2 régimes."""
    summ = pl.cov_eval_summary(
        rets_full,
        {"emp": pl.EmpiricalCovariance(), "lw": pl.LedoitWolfCovariance()},
        window=252, step=21,
    )
    assert summ.loc["lw", "condition_number"] < summ.loc["emp", "condition_number"]
    assert {"crise", "hors_crise"} <= set(pl.regime_split(ev_df).index)


# --------------------------------------------------------------------------- #
#  B-028 (F13) : condition_number signale une matrice non PSD                 #
# --------------------------------------------------------------------------- #
def _psd(n: int = 4, seed: int = 5) -> np.ndarray:
    A = np.random.default_rng(seed).normal(size=(n, n))
    return A @ A.T + 0.1 * np.eye(n)


def test_condition_number_psd_no_warning_value_unchanged() -> None:
    import warnings

    S = _psd()
    ev = np.linalg.eigvalsh(S)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c = pl.condition_number(S)
    assert c == float(ev.max() / max(ev.min(), 1e-18))


def test_condition_number_negative_eigenvalue_warns_value_unchanged() -> None:
    S = np.diag([1.0, 0.5, 0.2, -1e-3])
    with pytest.warns(RuntimeWarning, match="PSD"):
        c = pl.condition_number(S)
    assert c == pytest.approx(1.0 / 1e-18)   # valeur historique (clamp), inchangée


def test_condition_number_strict_raises() -> None:
    S = np.diag([1.0, 0.5, 0.2, -1e-3])
    with pytest.raises(ValueError, match="PSD"):
        pl.condition_number(S, strict=True)


def test_condition_number_strict_ok_on_psd() -> None:
    assert pl.condition_number(_psd(), strict=True) > 1


def test_condition_number_near_singular_psd_no_warning() -> None:
    import warnings

    S = np.diag([1.0, 0.5, 0.2, 1e-14])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c = pl.condition_number(S)
    assert c > 1e13


# --------------------------------------------------------------------------- #
#  B-046 : titre figé sur la fenêtre d'estimation                              #
# --------------------------------------------------------------------------- #
def _returns_with_frozen_asset(n: int = 420):
    import pandas as pd

    rng = np.random.default_rng(1)
    r = pd.DataFrame(rng.normal(0, 0.01, (n, 4)), columns=list("ABCD"),
                     index=pd.bdate_range("2020-01-01", periods=n))
    r["D"] = 0.0  # prix constant : aucune cotation sur toute la période
    return r


def test_constant_correlation_names_frozen_asset_and_window() -> None:
    r = _returns_with_frozen_asset()
    with pytest.raises(ValueError, match=r"variance nulle.*\[.D.\].*2020-01-01"):
        pl.ConstantCorrelationCovariance().estimate(r.iloc[:252])


def test_rolling_cov_eval_frozen_asset_raises_clear_error() -> None:
    r = _returns_with_frozen_asset()
    with pytest.raises(ValueError, match="variance nulle"):
        pl.rolling_cov_eval(r, pl.ConstantCorrelationCovariance(), window=252, step=21)
