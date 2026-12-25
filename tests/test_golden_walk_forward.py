"""Golden tests des moteurs walk-forward ACTUELS (B-020, étape 1).

But : figer le comportement d'aujourd'hui avant toute unification des trois moteurs
(`backtest.walk_forward_backtest`, `markowitz.markowitz_walk_forward`, `cov_eval._iter_windows`
réutilisé par `mean_eval`). Les moteurs sont unifiés depuis dans `walk_forward.py`, valeurs
inchangées. Voir `docs/adr/0001-moteur-walk-forward-unique.md` (accepté).

Données : générées par code (graine fixe), 6 actifs fictifs, dont un qui n'existe qu'à partir
du jour 300 (sélection d'actifs PAR FENÊTRE). La longueur est choisie pour que la dernière
fenêtre de test n'ait qu'UNE observation : les deux moteurs de portefeuille la gardent (un jour
détenu compte), les évaluations l'écartent (une covariance demande 2 observations ; audit F15),
ce que les valeurs figées enregistrent.

Valeurs figées : `tests/golden_walk_forward_values.py`, généré par
    python tests/test_golden_walk_forward.py
Le régénérer est un CHANGEMENT DE RÉSULTAT : à justifier dans le ticket (ADR 0001, §Procédure).

La proposition B-020 a ensuite changé des valeurs (ADR 0001).
"""
from __future__ import annotations

import importlib.util
import math
import pprint
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":  # régénération hors pytest : rendre le paquet importable
    sys.path.insert(0, str(HERE.parent))

import portfolio_lab as pl  # noqa: E402
from portfolio_lab import backtest as bt  # noqa: E402
from portfolio_lab.cov_eval import rolling_cov_eval  # noqa: E402
from portfolio_lab.markowitz import make_variant, markowitz_walk_forward  # noqa: E402
from portfolio_lab.mean_eval import rolling_mean_eval  # noqa: E402

GOLDEN_FILE = HERE / "golden_walk_forward_values.py"
SEED = 20261210
TICKERS = ["G1", "G2", "G3", "G4", "G5", "G6"]  # noms fictifs
LATE_TICKER, LATE_START = "G6", 300
WINDOW, STEP = 120, 20
N_RETURNS = WINDOW + 22 * STEP + 1  # dernière fenêtre de test : 1 seule observation
RF = 0.02
# Tolérances : mêmes données, même solveur (CLARABEL épinglé) ; marge pour BLAS/plateforme.
RTOL, ATOL = 1e-6, 1e-9
W_ATOL = 1e-6  # poids (un poids nul peut sortir à ±1e-9 du solveur)


# --------------------------------------------------------------------------- #
#  Données synthétiques                                                        #
# --------------------------------------------------------------------------- #
def make_prices() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    n = N_RETURNS + 1
    market = rng.normal(0.0003, 0.009, n)
    beta = np.array([1.1, 0.9, 1.3, 0.7, 1.0, 1.2])
    alpha = np.array([0.0003, 0.0001, -0.0002, 0.0002, 0.0, 0.0004])
    idio = rng.normal(0.0, 1.0, (n, 6)) * np.array([0.011, 0.008, 0.015, 0.007, 0.010, 0.013])
    r = alpha + np.outer(market, beta) + idio
    r[0] = 0.0
    px = pd.DataFrame(100.0 * np.cumprod(1.0 + r, axis=0),
                      index=pd.bdate_range("2021-01-04", periods=n), columns=TICKERS)
    px.iloc[:LATE_START, TICKERS.index(LATE_TICKER)] = np.nan  # actif coté plus tard
    return px


def _returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Rendements des harnais Markowitz/éval : NaN gardés par colonne."""
    return prices.sort_index().ffill().pct_change().dropna(how="all")


# --------------------------------------------------------------------------- #
#  Configurations de référence                                                 #
# --------------------------------------------------------------------------- #
def _bt_cfg(**kw) -> bt.WalkForwardBacktestConfig:
    base = dict(estimation_window=WINDOW, holding_period=STEP, transaction_cost_bps=10.0,
                frequency="daily", risk_free_annual=RF)
    base.update(kw)
    return bt.WalkForwardBacktestConfig(**base)


def _flaky_inverse_vol():
    """Poids 1/vol sans solveur, qui échoue une fenêtre sur trois (fallback déterministe)."""
    calls = {"n": 0}

    def fn(train: pd.DataFrame) -> pd.Series:
        calls["n"] += 1
        if calls["n"] % 3 == 0:
            raise RuntimeError("échec simulé")
        inv = 1.0 / train.std(ddof=1)
        return inv / inv.sum()

    return fn


def backtest_cases(prices: pd.DataFrame) -> dict:
    """backtest.py : via l'adaptateur (configs réelles) et en direct (règles de fallback)."""
    minvar = pl.ExperimentConfig(cov_estimator=pl.LedoitWolfCovariance(),
                                 objective="min_variance", optimizer=pl.CVXPYOptimizer(),
                                 long_only=True, w_max=0.5, risk_free_annual=RF)
    maxsharpe = pl.ExperimentConfig(mean_estimator=pl.SampleMean(),
                                    cov_estimator=pl.EmpiricalCovariance(),
                                    objective="max_sharpe", optimizer=pl.CVXPYOptimizer(),
                                    long_only=True, w_max=0.4, risk_free_annual=RF)
    riskparity = pl.ExperimentConfig(cov_estimator=pl.EmpiricalCovariance(),
                                     optimizer=pl.InverseVolatilityOptimizer(),
                                     long_only=True, w_max=1.0, risk_free_annual=RF)
    return {
        "bt_minvar_lw": pl.run_walk_forward(prices, minvar, backtest_config=_bt_cfg()),
        "bt_maxsharpe_sample": pl.run_walk_forward(prices, maxsharpe, backtest_config=_bt_cfg()),
        "bt_invvol_vs_minvar": pl.run_walk_forward(prices, riskparity, backtest_config=_bt_cfg(),
                                                   benchmark_config=minvar),
        "bt_fallback_equal_weight": bt.walk_forward_backtest(
            prices, _flaky_inverse_vol(), backtest_config=_bt_cfg(fallback="equal_weight"),
            label="flaky"),
        "bt_fallback_previous": bt.walk_forward_backtest(
            prices, _flaky_inverse_vol(), backtest_config=_bt_cfg(fallback="previous",
                                                                  transaction_cost_bps=25.0),
            label="flaky"),
    }


def markowitz_cases(prices: pd.DataFrame) -> dict:
    return {
        f"mk_{name}": markowitz_walk_forward(
            prices, make_variant(name, w_max=0.4), mean_estimator=pl.SampleMean(),
            cov_estimator=pl.LedoitWolfCovariance(), window=WINDOW, step=STEP, tc_bps=10.0,
            rf_annual=RF, label=name)
        for name in ("linear", "operational")
    }


def eval_cases(prices: pd.DataFrame) -> dict:
    rets = _returns(prices)
    return {
        "cov_eval_lw": rolling_cov_eval(rets, pl.LedoitWolfCovariance(), window=WINDOW, step=STEP),
        "mean_eval_sample": rolling_mean_eval(rets, pl.SampleMean(), window=WINDOW, step=STEP),
    }


# --------------------------------------------------------------------------- #
#  Résumé figé (types Python simples, régénérable)                             #
# --------------------------------------------------------------------------- #
def _num(x) -> float | None:
    x = float(x)
    return None if math.isnan(x) else x


def _summarize_portfolio(res) -> dict:
    w = res.weights_history
    return {
        "rebalance_dates": [d.strftime("%Y-%m-%d") for d in w.index],
        "history_rows": int(len(res.history)),
        # La colonne `turnover` (non nulle au 1er jour de chaque période) existe dans les deux
        # moteurs : sa somme et son nombre de valeurs > 0 fixent la définition des moyennes.
        "turnover_sum": _num(res.history["turnover"].fillna(0.0).sum()),
        "turnover_nonzero": int((res.history["turnover"] > 0).sum()),
        "columns_first": sorted(w.iloc[0].dropna().index),
        "columns_last": sorted(w.iloc[-1].dropna().index),
        "weights_first": {k: _num(v) for k, v in w.iloc[0].dropna().items()},
        "weights_last": {k: _num(v) for k, v in w.iloc[-1].dropna().items()},
        "metrics": {k: _num(v) for k, v in res.metrics.items()},
    }


def _summarize_eval(df: pd.DataFrame) -> dict:
    return {
        "test_starts": [d.strftime("%Y-%m-%d") for d in df.index],
        "column_means": {k: _num(v) for k, v in df.mean(numeric_only=True).items()},
    }


def compute_all() -> dict:
    prices = make_prices()
    out = {k: _summarize_portfolio(v) for k, v in backtest_cases(prices).items()}
    out.update({k: _summarize_portfolio(v) for k, v in markowitz_cases(prices).items()})
    out.update({k: _summarize_eval(v) for k, v in eval_cases(prices).items()})
    return out


def _load_golden() -> dict:
    spec = importlib.util.spec_from_file_location("golden_walk_forward_values", GOLDEN_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.GOLDEN


# --------------------------------------------------------------------------- #
#  Tests                                                                       #
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def actual() -> dict:
    return compute_all()


@pytest.fixture(scope="module")
def golden() -> dict:
    return _load_golden()


def test_same_cases(actual, golden) -> None:
    assert sorted(actual) == sorted(golden)


def _assert_close_dict(got: dict, want: dict, *, atol: float, where: str) -> None:
    assert sorted(got) == sorted(want), where
    for k in want:
        if want[k] is None:
            assert got[k] is None, f"{where}[{k}]"
        else:
            assert got[k] == pytest.approx(want[k], rel=RTOL, abs=atol), f"{where}[{k}]"


@pytest.mark.parametrize("case", [
    "bt_minvar_lw", "bt_maxsharpe_sample", "bt_invvol_vs_minvar",
    "bt_fallback_equal_weight", "bt_fallback_previous", "mk_linear", "mk_operational",
])
def test_portfolio_engine_golden(actual, golden, case) -> None:
    got, want = actual[case], golden[case]
    for key in ("rebalance_dates", "history_rows", "columns_first", "columns_last",
                "turnover_nonzero"):
        assert got[key] == want[key], f"{case}.{key}"
    assert got["turnover_sum"] == pytest.approx(want["turnover_sum"], rel=RTOL, abs=ATOL), case
    _assert_close_dict(got["weights_first"], want["weights_first"], atol=W_ATOL,
                       where=f"{case}.weights_first")
    _assert_close_dict(got["weights_last"], want["weights_last"], atol=W_ATOL,
                       where=f"{case}.weights_last")
    _assert_close_dict(got["metrics"], want["metrics"], atol=ATOL, where=f"{case}.metrics")


@pytest.mark.parametrize("case", ["cov_eval_lw", "mean_eval_sample"])
def test_eval_engine_golden(actual, golden, case) -> None:
    got, want = actual[case], golden[case]
    assert got["test_starts"] == want["test_starts"], case
    _assert_close_dict(got["column_means"], want["column_means"], atol=ATOL,
                       where=f"{case}.column_means")


def test_fixture_properties() -> None:
    """Les propriétés de données qui rendent ces golden tests utiles tiennent toujours."""
    prices = make_prices()
    rets = bt._default_compute_returns(prices.sort_index().ffill())
    assert len(rets) == N_RETURNS and (len(rets) - WINDOW) % STEP == 1
    assert prices[LATE_TICKER].isna().sum() == LATE_START


def test_frozen_divergences_between_engines(golden) -> None:
    """Écarts actuels entre moteurs, figés : l'ADR 0001 dit lesquels le moteur unique garde."""
    bt_dates = golden["bt_minvar_lw"]["rebalance_dates"]
    mk_dates = golden["mk_linear"]["rebalance_dates"]
    ev_dates = golden["cov_eval_lw"]["test_starts"]
    # F15 : A et B gardent la dernière fenêtre à 1 observation ; les évaluations C l'écartent,
    # une covariance réalisée demandant 2 observations.
    assert bt_dates == mk_dates
    assert mk_dates[:-1] == ev_dates
    # Sélection par fenêtre : l'actif coté tard entre en cours de route dans les deux moteurs.
    assert LATE_TICKER not in golden["bt_minvar_lw"]["columns_first"]
    assert LATE_TICKER in golden["bt_minvar_lw"]["columns_last"]
    assert LATE_TICKER in golden["mk_linear"]["columns_last"]
    # Fallbacks comptés par backtest.py (1 fenêtre sur 3 échoue).
    assert golden["bt_fallback_equal_weight"]["metrics"]["Fallback count"] == len(bt_dates) // 3
    # « Average turnover » : une seule définition dans A et B, par rebalancement (somme / nombre
    # de fenêtres, turnover nul compris). A garde la moyenne par jour sous « Average daily … ».
    for name in ("bt_minvar_lw", "bt_maxsharpe_sample", "bt_fallback_previous",
                 "mk_linear", "mk_operational"):
        g = golden[name]
        assert g["metrics"]["Average turnover"] == pytest.approx(
            g["turnover_sum"] / len(g["rebalance_dates"]), rel=RTOL)
    for name in ("bt_minvar_lw", "bt_maxsharpe_sample", "bt_fallback_previous"):
        g = golden[name]
        assert g["metrics"]["Average daily turnover"] == pytest.approx(
            g["turnover_sum"] / g["history_rows"], rel=RTOL)
    for name in ("mk_linear", "mk_operational"):
        g = golden[name]
        # « Rebalances » de markowitz compte les rebalancements à turnover > 0 seulement.
        assert g["metrics"]["Rebalances"] == g["turnover_nonzero"]
    # « Rebalance count » de backtest.py compte TOUTES les fenêtres, même à turnover nul.
    assert golden["bt_fallback_previous"]["metrics"]["Rebalance count"] == len(bt_dates)
    assert golden["bt_fallback_previous"]["turnover_nonzero"] < len(bt_dates)


# Fenêtres où l'optimiseur de B échoue : la 1re, deux de suite, puis celle où G6 entre dans l'univers.
MK_FAIL_WINDOWS = (0, 5, 6, 15)


class _FlakyMarkowitz:
    """Optimiseur factice pour B, sans solveur : échoue sur `MK_FAIL_WINDOWS`."""

    def __init__(self) -> None:
        self.calls = 0

    def solve(self, mu, Sigma, **kwargs) -> np.ndarray:
        k = self.calls
        self.calls += 1
        if k in MK_FAIL_WINDOWS:
            raise ValueError("échec simulé")
        w = np.arange(1.0, len(mu) + 1.0) + k % 3  # jamais 1/N, change d'une fenêtre à l'autre
        return w / w.sum()


def test_markowitz_fallback_previous_else_equal_weight() -> None:
    """Repli de B (`markowitz_walk_forward`) : poids précédents, sinon 1/N.

    Aucune valeur générée : les poids attendus se déduisent de la règle.
    """
    res = markowitz_walk_forward(
        make_prices(), _FlakyMarkowitz(), mean_estimator=pl.SampleMean(),
        cov_estimator=pl.EmpiricalCovariance(), window=WINDOW, step=STEP)
    assert res.metrics["Fallback count"] == len(MK_FAIL_WINDOWS)  # replis de B comptés
    w = res.weights_history  # NaN = actif pas encore dans l'univers

    first = w.iloc[0].dropna()  # rien à reprendre : 1/N sur les actifs disponibles
    assert LATE_TICKER not in first.index
    assert first.to_numpy() == pytest.approx(np.full(len(first), 1.0 / len(first)))

    # Ensuite : allocation précédente APRÈS dérive (B-056), 0 pour un nouvel entrant.
    rets = _returns(make_prices())
    for k in MK_FAIL_WINDOWS[1:]:
        got = w.iloc[k].dropna()
        before = w.iloc[k - 1].dropna()
        block = rets.iloc[WINDOW + (k - 1) * STEP:WINDOW + k * STEP][before.index]
        grown = (1 + block).prod() * before
        want = (grown / grown.sum()).reindex(got.index).fillna(0.0)
        assert res.history["turnover"].iloc[k * STEP] == 0.0, f"fenêtre {k}"
        assert got.to_numpy() == pytest.approx(want.to_numpy()), f"fenêtre {k}"
    assert pd.isna(w.iloc[14][LATE_TICKER]) and w.iloc[15][LATE_TICKER] == 0.0


if __name__ == "__main__":
    header = (
        '"""Valeurs figées des golden tests walk-forward (B-020 étape 1). NE PAS ÉDITER À LA MAIN.\n\n'
        "Généré par `python tests/test_golden_walk_forward.py` sur le code des moteurs ACTUELS.\n"
        "Toute régénération change un résultat de référence : la justifier dans le ticket\n"
        '(docs/adr/0001-moteur-walk-forward-unique.md, §Procédure)."""\n\n'
    )
    body = "GOLDEN = " + pprint.pformat(compute_all(), width=100, sort_dicts=True) + "\n"
    GOLDEN_FILE.write_text(header + body, encoding="utf-8")
    print(f"écrit : {GOLDEN_FILE}")
