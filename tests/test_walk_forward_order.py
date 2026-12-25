"""Moteur walk-forward partagé : fenêtre inexploitable au milieu, ordre des appels (audit B-020)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from portfolio_lab import backtest as bt
from portfolio_lab.estimators import EmpiricalCovariance, SampleMean
from portfolio_lab.markowitz import markowitz_walk_forward
from portfolio_lab.walk_forward import iter_windows


def _returns(n: int) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(0.0004, 0.01, (n, 3)), columns=list("XYZ"),
                        index=pd.bdate_range("2021-01-04", periods=n))


def test_unusable_middle_window_does_not_stop_the_next_ones() -> None:
    rets = _returns(12)
    rets.iloc[4] = np.nan  # rend la fenêtre d'estimation [3, 6) inutilisable
    dates = [d for d, _, _ in iter_windows(rets, 3, 3, min_test_len=1)]
    assert rets.index[6] not in dates
    assert dates[-1] == rets.index[9]


def test_markowitz_warning_gives_the_date_of_the_failing_window(capsys) -> None:
    class FailsOnce:
        calls = 0

        def solve(self, mu, Sigma, **kwargs) -> np.ndarray:
            self.calls += 1
            if self.calls == 2:
                raise ValueError("échec simulé")
            return np.full(len(mu), 1.0 / len(mu))

    rets = _returns(20)
    markowitz_walk_forward(None, FailsOnce(), mean_estimator=SampleMean(),
                           cov_estimator=EmpiricalCovariance(), window=5, step=5, returns=rets)
    out = capsys.readouterr().out
    assert out.count("[WARN]") == 1 and str(rets.index[10].date()) in out


def test_strategy_is_called_before_the_benchmark() -> None:
    """L'ordre compte si les deux partagent un générateur aléatoire."""
    calls = []

    def record(name: str):
        def fn(train: pd.DataFrame) -> np.ndarray:
            calls.append(name)
            return np.ones(train.shape[1])
        return fn

    prices = 100.0 * (1.0 + _returns(20)).cumprod()
    bt.walk_forward_backtest(prices, record("stratégie"), benchmark_weights_fn=record("benchmark"),
                             backtest_config=bt.WalkForwardBacktestConfig(estimation_window=5,
                                                                          holding_period=5))
    assert calls and calls == ["stratégie", "benchmark"] * (len(calls) // 2)
