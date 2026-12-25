"""Golden tests des moteurs walk-forward sur des prix TROUÉS (B-020, étape 0, ADR 0001).

Les golden de `test_golden_walk_forward.py` n'ont aucun trou intérieur : le `ffill` des moteurs
A (`backtest.py`) et B (`markowitz.py`) n'y est pas exercé. Ici, les mêmes prix synthétiques
reçoivent deux trous, sans toucher aux valeurs déjà figées.

Valeurs figées : `tests/golden_gap_values.py`, généré par
    python tests/test_golden_gap.py
Le régénérer est un CHANGEMENT DE RÉSULTAT : à justifier (ADR 0001, §Procédure).

Les cas C (`cov_eval`, `mean_eval`) reçoivent des rendements de l'appelant (`_returns`, qui fait
le `ffill`) : ils figent la chaîne prix troués → évaluation, pas un `ffill` du moteur.

Comportement douteux connu, figé tel quel par le cas `bt_minvar_lw_log` : en mode log, A compose
la NAV avec `1 + r_log`, ce qui n'est pas la valeur d'un portefeuille. Le corriger changera ces
valeurs : à traiter à part, avec justification.
"""
from __future__ import annotations

import importlib.util
import pprint
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":  # régénération hors pytest : rendre le paquet importable
    sys.path.insert(0, str(HERE.parent))

import test_golden_walk_forward as g  # noqa: E402

import portfolio_lab as pl  # noqa: E402
from portfolio_lab import backtest as bt  # noqa: E402
from portfolio_lab.markowitz import markowitz_walk_forward  # noqa: E402

GOLDEN_FILE = HERE / "golden_gap_values.py"

# Positions en LIGNES DE PRIX (le rendement i correspond à la ligne i + 1).
LONG_GAP_TICKER, LONG_GAP = "G4", range(258, 265)    # à cheval sur le rebalancement k=7
SHORT_GAP_TICKER, SHORT_GAP = "G2", range(468, 471)  # dans la détention k=17 (lignes 461 à 480)
GAP_WINDOWS = (7, 17)


def make_gap_prices() -> pd.DataFrame:
    px = g.make_prices()
    px.iloc[list(LONG_GAP), px.columns.get_loc(LONG_GAP_TICKER)] = np.nan
    px.iloc[list(SHORT_GAP), px.columns.get_loc(SHORT_GAP_TICKER)] = np.nan
    return px


def _backtest_cases(prices: pd.DataFrame) -> dict:
    """A, min-variance Ledoit-Wolf, rendements simples puis logarithmiques."""
    return {
        f"bt_minvar_lw_{mode}": pl.run_walk_forward(
            prices,
            pl.ExperimentConfig(cov_estimator=pl.LedoitWolfCovariance(), return_mode=mode,
                                objective="min_variance", optimizer=pl.CVXPYOptimizer(),
                                long_only=True, w_max=0.5, risk_free_annual=g.RF),
            backtest_config=g._bt_cfg())
        for mode in ("simple", "log")
    }


def _summarize(res) -> dict:
    out = g._summarize_portfolio(res)
    for k in GAP_WINDOWS:  # poids des fenêtres que les trous traversent
        out[f"weights_window_{k}"] = {
            t: g._num(v) for t, v in res.weights_history.iloc[k].dropna().items()}
    return out


def compute_all() -> dict:
    prices = make_gap_prices()
    out = {k: _summarize(v) for k, v in _backtest_cases(prices).items()}
    out.update({k: _summarize(v) for k, v in g.markowitz_cases(prices).items()})
    out.update({k: g._summarize_eval(v) for k, v in g.eval_cases(prices).items()})
    return out


def _load_golden() -> dict:
    spec = importlib.util.spec_from_file_location("golden_gap_values", GOLDEN_FILE)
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


@pytest.mark.parametrize("case", [
    "bt_minvar_lw_simple", "bt_minvar_lw_log", "mk_linear", "mk_operational",
])
def test_portfolio_engine_golden_gap(actual, golden, case) -> None:
    got, want = actual[case], golden[case]
    for key in ("rebalance_dates", "history_rows", "columns_first", "columns_last",
                "turnover_nonzero"):
        assert got[key] == want[key], f"{case}.{key}"
    assert got["turnover_sum"] == pytest.approx(want["turnover_sum"], rel=g.RTOL, abs=g.ATOL), case
    for key in ("weights_first", "weights_last",
                *(f"weights_window_{k}" for k in GAP_WINDOWS)):
        g._assert_close_dict(got[key], want[key], atol=g.W_ATOL, where=f"{case}.{key}")
    g._assert_close_dict(got["metrics"], want["metrics"], atol=g.ATOL, where=f"{case}.metrics")


@pytest.mark.parametrize("case", ["cov_eval_lw", "mean_eval_sample"])
def test_eval_engine_golden_gap(actual, golden, case) -> None:
    got, want = actual[case], golden[case]
    assert got["test_starts"] == want["test_starts"], case
    g._assert_close_dict(got["column_means"], want["column_means"], atol=g.ATOL,
                         where=f"{case}.column_means")


def test_gap_fixture_properties() -> None:
    """Les trous sont intérieurs et placés où les commentaires le disent."""
    px = make_gap_prices()
    for ticker, gap in ((LONG_GAP_TICKER, LONG_GAP), (SHORT_GAP_TICKER, SHORT_GAP)):
        col = px[ticker]
        assert col.isna().sum() == len(gap) and col.iloc[list(gap)].isna().all()
        assert not np.isnan(col.iloc[gap[0] - 1]) and not np.isnan(col.iloc[gap[-1] + 1])
    # Ligne de prix du premier jour détenu au rebalancement k.
    first_row = {k: g.WINDOW + k * g.STEP + 1 for k in (7, 8, 17, 18)}
    assert LONG_GAP[0] < first_row[7] < LONG_GAP[-1]
    assert first_row[17] < SHORT_GAP[0] and SHORT_GAP[-1] < first_row[18] - 1


class _EqualWeight:
    """Optimiseur factice pour B, sans solveur : toujours 1/N."""

    def solve(self, mu, Sigma, **kwargs) -> np.ndarray:
        return np.full(len(mu), 1.0 / len(mu))


def _run_a(prices: pd.DataFrame, mode: str):
    return bt.walk_forward_backtest(
        prices, lambda train: np.full(train.shape[1], 1.0 / train.shape[1]),
        backtest_config=bt.WalkForwardBacktestConfig(estimation_window=3, holding_period=3,
                                                     transaction_cost_bps=0.0),
        compute_returns_fn=pl.build_compute_returns_fn(
            pl.ExperimentConfig(return_mode=mode)))


def _run_b(prices: pd.DataFrame, mode: str):
    return markowitz_walk_forward(
        prices, _EqualWeight(), mean_estimator=pl.SampleMean(),
        cov_estimator=pl.EmpiricalCovariance(), window=3, step=3, tc_bps=0.0)


@pytest.mark.parametrize("run, mode, catch_up", [
    (_run_a, "simple", 0.21), (_run_a, "log", float(np.log(1.21))), (_run_b, "simple", 0.21),
], ids=["A-simple", "A-log", "B"])
def test_gap_gives_zero_then_catch_up_return(run, mode, catch_up) -> None:
    """Prix 100, puis trou de 3 jours à cheval sur un rebalancement, puis 121.

    Deux actifs en 1/N, sans coûts : le jour troué rapporte 0, le jour du retour rapporte la
    moitié du rattrapage, et l'actif troué reste dans l'univers.
    """
    nan = np.nan
    prices = pd.DataFrame(
        {"PLAT": [100.0] * 10,
         "TROU": [100.0, 100.0, 100.0, 100.0, 100.0, nan, nan, nan, 121.0, 121.0]},
        index=pd.bdate_range("2021-01-04", periods=10))
    with warnings.catch_warnings():
        # pandas 2 : `pct_change` comble encore les trous lui-même, avec un FutureWarning. En
        # erreur, il rend visible la perte du `ffill` du moteur (pandas 3 ne comble plus rien).
        warnings.simplefilter("error", FutureWarning)
        res = run(prices, mode)
    # Rendements détenus : lignes de prix 4 à 9, rebalancements aux lignes 4 et 7.
    assert res.history["strategy_return"].to_numpy() == pytest.approx(
        [0.0, 0.0, 0.0, 0.0, catch_up / 2, 0.0])
    assert list(res.weights_history.index) == [prices.index[4], prices.index[7]]
    assert res.weights_history["TROU"].to_numpy() == pytest.approx([0.5, 0.5])


if __name__ == "__main__":
    header = (
        '"""Valeurs figées des golden tests à prix troués (B-020 étape 0). NE PAS ÉDITER À LA MAIN.'
        "\n\nGénéré par `python tests/test_golden_gap.py` sur le code des moteurs ACTUELS.\n"
        "Toute régénération change un résultat de référence : la justifier dans le ticket\n"
        '(docs/adr/0001-moteur-walk-forward-unique.md, §Procédure)."""\n\n'
    )
    body = "GOLDEN = " + pprint.pformat(compute_all(), width=100, sort_dicts=True) + "\n"
    GOLDEN_FILE.write_text(header + body, encoding="utf-8")
    print(f"écrit : {GOLDEN_FILE}")
