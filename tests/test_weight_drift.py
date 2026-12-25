"""B-056 : les poids dérivent entre deux rebalancements (quantités fixes)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio_lab import backtest as bt
from portfolio_lab.estimators import EmpiricalCovariance, SampleMean
from portfolio_lab.markowitz import markowitz_walk_forward
from portfolio_lab.walk_forward import iter_windows, run_windows

WINDOW, STEP = 20, 5


def make_returns(n: int = WINDOW + 6 * STEP, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0.001, 0.03, (n, 3)), columns=list("XYZ"),
                        index=pd.bdate_range("2021-01-04", periods=n))


def _fixed(*values):
    """`weights_fn` qui vise toujours les mêmes poids."""
    def fn(train, prev):
        return pd.Series(values, index=train.columns, dtype=float), 0
    return fn


def _two_windows(rows):
    """Un jour d'estimation, puis deux fenêtres de deux jours."""
    r = pd.DataFrame([[0.0, 0.0], *rows], columns=["A", "B"],
                     index=pd.bdate_range("2021-01-04", periods=1 + len(rows)))
    return iter_windows(r, 1, 2, min_test_len=1)


ROWS = [[0.10, 0.0], [0.10, -0.50], [0.0, 0.0], [0.0, 0.0]]


def test_two_assets_by_hand() -> None:
    history, weights = run_windows(_two_windows(ROWS), _fixed(0.5, 0.5), cost_rate=0.01)
    # V = 1 ; 1.05 ; 0.5*1.21 + 0.5*0.5 = 0.855. Achat initial : rotation 1.
    assert history["strategy_return"].iloc[0] == pytest.approx(0.05 - 0.01)
    assert history["strategy_return"].iloc[1] == pytest.approx(0.855 / 1.05 - 1)
    drifted = np.array([0.605, 0.25]) / 0.855  # le coût n'entre pas dans la dérive
    turnover = np.abs(0.5 - drifted).sum()
    assert history["turnover"].iloc[2] == pytest.approx(turnover)
    assert history["strategy_return"].iloc[2] == pytest.approx(-turnover * 0.01)
    assert (weights == 0.5).all().all()  # l'historique garde les cibles
    assert (history["leverage"] == 1.0).all()


def test_negative_weights() -> None:
    history, _ = run_windows(_two_windows(ROWS), _fixed(1.5, -0.5), cost_rate=0.0)
    v1, v2 = 1.5 * 1.1 - 0.5, 1.5 * 1.21 - 0.5 * 0.5
    assert history["strategy_return"].iloc[:2].to_numpy() == pytest.approx([v1 - 1, v2 / v1 - 1])
    drifted = np.array([1.5 * 1.21, -0.5 * 0.5]) / v2
    assert history["turnover"].iloc[2] == pytest.approx(np.abs([1.5, -0.5] - drifted).sum())


def test_cash_earns_nothing() -> None:
    history, _ = run_windows(_two_windows(ROWS), _fixed(0.4, 0.2), cost_rate=0.0)
    v1, v2 = 0.4 + 0.4 * 1.1 + 0.2, 0.4 + 0.4 * 1.21 + 0.2 * 0.5
    assert history["strategy_return"].iloc[:2].to_numpy() == pytest.approx([v1 - 1, v2 / v1 - 1])
    drifted = np.array([0.4 * 1.21, 0.2 * 0.5]) / v2
    assert history["turnover"].iloc[2] == pytest.approx(np.abs([0.4, 0.2] - drifted).sum())


@pytest.mark.parametrize("values", [(1.5, -0.5), (0.0, 1.5)])
def test_non_positive_value_is_an_error(values) -> None:
    rows = [[-0.9, 0.0], [0.0, 0.0]] if values[0] else [[0.0, -0.7], [0.0, 0.0]]
    with pytest.raises(ValueError, match="valeur du portefeuille"):
        run_windows(_two_windows(rows), _fixed(*values), cost_rate=0.0)


def test_ruin_inside_the_window_is_an_error_even_if_the_value_recovers() -> None:
    # V = −0,25 le premier jour, puis 1,15 : la fin de fenêtre seule ne montrerait rien.
    with pytest.raises(ValueError, match="valeur du portefeuille"):
        run_windows(_two_windows([[2.5, 0.0], [-0.8, 0.0]]), _fixed(-0.5, 1.5), cost_rate=0.0)


def test_a_tiny_trade_is_counted() -> None:
    rows = [[2e-6, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
    history, _ = run_windows(_two_windows(rows), _fixed(0.5, 0.5), cost_rate=0.0)
    assert history["turnover"].iloc[2] == pytest.approx(1e-6, rel=1e-3)


def test_one_day_holding_returns_are_those_of_constant_weights() -> None:
    rets = make_returns()
    history, _ = run_windows(iter_windows(rets, WINDOW, 1, min_test_len=1),
                             _fixed(0.5, 0.3, 0.2), cost_rate=0.0)
    want = rets.iloc[WINDOW:] @ pd.Series({"X": 0.5, "Y": 0.3, "Z": 0.2})
    np.testing.assert_allclose(history["strategy_return"], want, rtol=0, atol=1e-15)


def _run_a(rets, optimize, **kw):
    return bt.walk_forward_backtest(
        rets, optimize, compute_returns_fn=lambda _: rets,
        backtest_config=bt.WalkForwardBacktestConfig(estimation_window=WINDOW,
                                                     holding_period=STEP, **kw))


def _equal(train):
    return np.full(train.shape[1], 1.0 / train.shape[1])


def _window_turnover(res, column="turnover") -> np.ndarray:
    return res.history.loc[res.history["rebalance"] == 1, column].to_numpy()


def test_equal_weight_trades_at_every_rebalance_strategy_and_benchmark() -> None:
    res = _run_a(make_returns(), _equal)
    assert (_window_turnover(res)[1:] > 1e-3).all()
    np.testing.assert_allclose(_window_turnover(res, "benchmark_turnover"),
                               _window_turnover(res), rtol=0, atol=1e-12)


def test_previous_fallback_trades_nothing() -> None:
    calls = []

    def once(train):
        calls.append(1)
        if len(calls) > 1:
            raise ValueError("échec simulé")
        return np.array([0.5, 0.3, 0.2])

    res = _run_a(make_returns(), once, fallback="previous")
    assert res.metrics["Fallback count"] == len(calls) - 1
    assert (_window_turnover(res)[1:] == 0.0).all()
    # Ne rien échanger : la NAV est celle du premier achat gardé jusqu'au bout.
    rets = make_returns().iloc[WINDOW:]
    value = (1 + rets).cumprod() @ np.array([0.5, 0.3, 0.2])
    np.testing.assert_allclose(res.history["strategy_nav"],
                               value * (1 - 0.001 / value.iloc[0]), rtol=1e-12)


class _ReadsPrevious:
    """Optimiseur de B : mélange 1/N et le portefeuille reçu ; échoue aux appels `failing`."""

    def __init__(self, failing=()):
        self.failing, self.seen = set(failing), []

    def solve(self, mu, Sigma, *, w_prev=None, **kwargs):
        self.seen.append(np.array(w_prev))
        if len(self.seen) - 1 in self.failing:
            raise ValueError("échec simulé")
        return 0.5 * np.full(len(mu), 1.0 / len(mu)) + 0.5 * (
            w_prev if w_prev.sum() else np.full(len(mu), 1.0 / len(mu)))


def _run_b(rets, optimizer):
    return markowitz_walk_forward(rets, optimizer, mean_estimator=SampleMean(),
                                  cov_estimator=EmpiricalCovariance(), window=WINDOW, step=STEP,
                                  returns=rets)


def _drift(weights: pd.Series, block: pd.DataFrame) -> np.ndarray:
    grown = (1 + block).prod() * weights
    return (grown / (1 - weights.sum() + grown.sum())).to_numpy()


def test_markowitz_receives_drifted_weights_and_previous_fallback_trades_nothing() -> None:
    rets = make_returns()
    opt = _ReadsPrevious(failing=(2, 4))
    res = _run_b(rets, opt)
    assert (opt.seen[0] == 0).all()
    for k in range(1, len(opt.seen)):
        start = WINDOW + (k - 1) * STEP
        want = _drift(res.weights_history.iloc[k - 1], rets.iloc[start:start + STEP])
        np.testing.assert_allclose(opt.seen[k], want, rtol=0, atol=1e-14)
    turnover = res.history["turnover"].iloc[::STEP].to_numpy()
    assert (turnover[[2, 4]] == 0.0).all() and (turnover[[1, 3, 5]] > 0).all()
    assert res.metrics["Rebalances"] == len(turnover) - 2


def _reference_hold(rets, weights, cost_rate):
    """`hold(drift=True)` de `docs/recalculs/verif_methodes.py`, réécrite ici."""
    out, turnover, prev = [], [], pd.Series(0.0, index=rets.columns)
    dates = [*weights.index, None]
    for d, nxt in zip(dates[:-1], dates[1:]):
        w = weights.loc[d]
        block = rets.loc[d:nxt].iloc[:-1] if nxt is not None else rets.loc[d:]
        t = float((w - prev).abs().sum())
        value = (1 + block).cumprod() @ w
        r = value / value.shift(1).fillna(1.0) - 1
        prev = (1 + block).prod() * w
        prev = prev / prev.sum()
        r.iloc[0] -= t * cost_rate
        out.append(r)
        turnover.append(t)
    return pd.concat(out), np.array(turnover)


def test_engine_matches_the_independent_reference() -> None:
    def inverse_vol(train):
        inv = 1.0 / train.std(ddof=1)
        return inv / inv.sum()

    rets = make_returns(WINDOW + 6 * STEP + 2)  # dernière fenêtre courte
    res = _run_a(rets, inverse_vol)
    returns, turnover = _reference_hold(rets, res.weights_history, 0.001)
    np.testing.assert_allclose(res.history["strategy_return"], returns, rtol=0, atol=1e-14)
    np.testing.assert_allclose(_window_turnover(res), turnover, rtol=0, atol=1e-14)


@pytest.mark.parametrize("engine", ["A", "B"])
def test_changing_the_future_changes_no_past_weight_or_return(engine) -> None:
    rets = make_returns()
    k = 3
    start = WINDOW + k * STEP
    future = rets.copy()
    future.iloc[start:] = make_returns(len(rets) - start, seed=99).to_numpy()

    def run(data):
        if engine == "B":
            return _run_b(data, _ReadsPrevious(failing=(2,)))
        calls = []

        def optimize(train):
            calls.append(1)
            if len(calls) == k + 1:  # repli « previous » à la première fenêtre modifiée
                raise ValueError("échec simulé")
            return _equal(train)

        return _run_a(data, optimize, fallback="previous")

    before, after = run(rets), run(future)
    pd.testing.assert_frame_equal(after.weights_history.iloc[:k + 1],
                                  before.weights_history.iloc[:k + 1])
    past = start - WINDOW
    pd.testing.assert_frame_equal(after.history.iloc[:past], before.history.iloc[:past])
    assert not after.history["strategy_return"].equals(before.history["strategy_return"])
