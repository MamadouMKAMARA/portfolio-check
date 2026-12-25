"""`portfolio_lab/benchmarking.py` (test_pipeline.py §6 et §7)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import portfolio_lab as pl


@pytest.fixture(scope="module")
def oos_results(prices, experiment_cfg, bt_cfg):
    variants = {
        "empirique": replace(experiment_cfg, cov_estimator=pl.EmpiricalCovariance()),
        "ewma0.94": replace(experiment_cfg, cov_estimator=pl.EWMACovariance(0.94)),
        "ledoit": replace(experiment_cfg, cov_estimator=pl.LedoitWolfCovariance()),
        "oas": replace(experiment_cfg, cov_estimator=pl.OASCovariance()),
    }
    return pl.run_oos_benchmark(prices, variants, backtest_config=bt_cfg)


NAMES = ["empirique", "ewma0.94", "ledoit", "oas"]


def test_metrics_table(oos_results) -> None:
    """§6 : une ligne par variante, colonnes de la table comparative."""
    mt = pl.metrics_table(oos_results)
    cols = ["CAGR (%)", "Vol annualized (%)", "Sharpe", "Max drawdown (%)", "Average turnover"]
    assert list(mt.index) == NAMES
    assert np.isfinite(mt[cols].astype(float).values).all()


def test_weight_stability(oos_results) -> None:
    """§6 : stabilité des poids, une ligne par variante."""
    ws = pl.weight_stability(oos_results)
    assert list(ws.index) == NAMES
    assert {"turnover moyen", "Herfindahl moyen", "N actifs effectifs"} <= set(ws.columns)


def test_tail_metrics_table(oos_results) -> None:
    """§6 : métriques de queue, une ligne par variante."""
    tm = pl.tail_metrics_table(oos_results, periods_per_year_=252, rf_annual=0.04)
    assert list(tm.index) == NAMES
    assert {"Sortino", "Calmar", "VaR 5% (%)", "CVaR 5% (%)", "Skew", "Kurtosis"} <= set(tm.columns)


def test_train_test_split_evaluation(prices, experiment_cfg) -> None:
    """§7 : split passé/futur + allocation de 100 000 €."""
    ex = pl.train_test_split_evaluation(
        prices, experiment_cfg, split_date="2024-06-30", capital=100_000.0,
        frequency="daily", rf_annual=0.04,
    )
    assert ex["n_past"] > 0 and ex["n_future"] > 0
    assert ex["n_past"] + ex["n_future"] == len(prices)
    assert str(ex["split_date"])[:10] == "2024-06-30"
    alloc = ex["allocation"]
    assert {"poids (%)", "montant"} <= set(alloc.columns)
    assert len(ex["comparison"]) == 2  # stratégie vs 1/N


# --------------------------------------------------------------------------- #
#  B-029 (F14) : actifs détenus sans données futures signalés                  #
# --------------------------------------------------------------------------- #
_SPLIT = dict(split_date="2024-06-30", capital=100_000.0, frequency="daily", rf_annual=0.04)


def _drop_held_asset_in_future(monkeypatch):
    """Simule un actif détenu sans données futures : le 2e appel à compute_returns
    (rendements du futur) perd la colonne du premier actif détenu. Renvoie son nom."""
    import portfolio_lab.benchmarking as bm

    real = bm.compute_returns
    state = {"calls": 0, "dropped": None}

    def fake(px, mode="simple"):
        out = real(px, mode)
        state["calls"] += 1
        if state["calls"] == 2:
            state["dropped"] = out.columns[0]
            out = out.drop(columns=out.columns[0])
        return out

    monkeypatch.setattr(bm, "compute_returns", fake)
    return state


def test_split_missing_held_asset_warns_and_is_reported(
        prices, experiment_cfg, monkeypatch) -> None:
    """Poids 1/N : tous les actifs sont détenus, celui qui perd ses données futures
    est nommé dans le warning et dans `missing_assets`."""
    cfg = replace(experiment_cfg, optimizer=pl.EqualWeightOptimizer())
    state = _drop_held_asset_in_future(monkeypatch)
    with pytest.warns(UserWarning, match="actifs détenus") as rec:
        ex = pl.train_test_split_evaluation(prices, cfg, **_SPLIT)
    assert ex["missing_assets"] == [state["dropped"]]
    assert any(state["dropped"] in str(w.message) for w in rec)


def test_split_complete_case_no_warning_and_unchanged(prices, experiment_cfg) -> None:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        ex = pl.train_test_split_evaluation(prices, experiment_cfg, **_SPLIT)
    assert ex["missing_assets"] == []
    # même résultat que le calcul historique : rendement futur = reindex + fillna(0)
    assert np.isfinite(ex["comparison"].astype(float).values).all()


# --------------------------------------------------------------------------- #
#  B-060 : exemple « passé / futur » à poids qui dérivent                      #
# --------------------------------------------------------------------------- #
def test_split_weights_drift_without_rebalancing() -> None:
    """Valeur = capital × (1 + r).cumprod() @ w : les poids dérivent, sans rééquilibrage.

    Trois actifs, poids 1/3, rendements futurs choisis à la main :
    jour 1 (+10 %, -5 %, 0 %), jour 2 (0 %, +20 %, -10 %).
    Dérive : (1,1 + 0,95 + 1,0)/3 = 1,01666... puis (1,1 + 1,14 + 0,9)/3 = 1,04666...
    Rééquilibré chaque jour : 1,01666... × (1 + 0,10/3) = 1,0505... (valeur différente).
    """
    import pandas as pd

    dates = pd.bdate_range("2024-01-01", periods=45)
    split = dates[39]  # 40 dates de passé ; le futur démarre à la date de coupure
    rng = np.random.default_rng(0)
    # petit bruit dans le passé pour que l'estimation soit définie ; ne change pas 1/N
    rows = list(100.0 * np.cumprod(1 + rng.normal(0, 0.001, (40, 3)), axis=0))
    for r in ([0.10, -0.05, 0.0], [0.0, 0.20, -0.10], [0.0, 0.0, 0.0],
              [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]):
        rows.append(rows[-1] * (1 + np.array(r)))
    px = pd.DataFrame(rows, index=dates, columns=["A", "B", "C"])

    cfg = pl.ExperimentConfig(
        universe=pl.StratifiedBySector(3), frequency="daily", return_mode="simple",
        cov_estimator=pl.EmpiricalCovariance(), objective="min_variance",
        optimizer=pl.EqualWeightOptimizer(), long_only=True, w_max=1.0,
    )
    ex = pl.train_test_split_evaluation(
        px, cfg, split_date=str(split.date()), capital=100_000.0, frequency="daily",
    )
    nav = ex["strategy_nav"]
    expected_day1 = 100_000 * (1.10 + 0.95 + 1.0) / 3
    expected_day2 = 100_000 * (1.10 + 0.95 * 1.20 + 1.0 * 0.90) / 3
    assert nav.iloc[0] == pytest.approx(expected_day1, rel=1e-9)
    assert nav.iloc[1] == pytest.approx(expected_day2, rel=1e-9)
    # 1/N de référence : mêmes quantités fixes
    assert ex["benchmark_nav"].iloc[1] == pytest.approx(expected_day2, rel=1e-9)
