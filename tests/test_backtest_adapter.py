"""`portfolio_lab/backtest_adapter.py` : walk-forward hors échantillon (test_pipeline.py §5)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import portfolio_lab as pl
from portfolio_lab.backtest import WalkForwardBacktestConfig, walk_forward_backtest

RF = 0.04

EXPECTED_METRICS = [
    "Total return (%)", "CAGR (%)", "Vol annualized (%)", "Sharpe", "Max drawdown (%)",
    "Benchmark total return (%)", "Benchmark Sharpe", "Tracking error (%)",
    "Average turnover", "Average benchmark turnover", "Average daily turnover",
    "Average daily benchmark turnover", "Rebalance count", "Fallback count",
]


def test_run_walk_forward(prices, experiment_cfg, bt_cfg) -> None:
    wf = pl.run_walk_forward(prices, experiment_cfg, backtest_config=bt_cfg, label="ewma_maxsharpe")
    for key in EXPECTED_METRICS:
        assert key in wf.metrics.index, key
    assert int(wf.metrics["Rebalance count"]) > 0
    assert np.isfinite(wf.metrics[EXPECTED_METRICS].astype(float)).all()


def _assert_sharpe_at(metrics, rf: float) -> None:
    for prefix, name in (("", "Sharpe"), ("Benchmark ", "Benchmark Sharpe")):
        cagr = metrics[f"{prefix}CAGR (%)"] / 100
        vol_key = "Benchmark vol annualized (%)" if prefix else "Vol annualized (%)"
        assert metrics[name] == pytest.approx((cagr - rf) / (metrics[vol_key] / 100)), name


def test_rf_default_is_none() -> None:
    assert WalkForwardBacktestConfig().risk_free_annual is None


@pytest.mark.parametrize(("bt_rf", "attendu"), [(None, RF), (0.0, 0.0), (0.02, 0.02)])
def test_run_walk_forward_rf(prices, experiment_cfg, bt_cfg, bt_rf, attendu) -> None:
    assert experiment_cfg.risk_free_annual == RF != 0.0
    wf = pl.run_walk_forward(prices, experiment_cfg,
                             backtest_config=replace(bt_cfg, risk_free_annual=bt_rf))
    _assert_sharpe_at(wf.metrics, attendu)


def test_direct_backtest_without_rf_uses_zero(prices, bt_cfg) -> None:
    wf = walk_forward_backtest(prices, lambda train: np.ones(train.shape[1]),
                               backtest_config=replace(bt_cfg, risk_free_annual=None))
    _assert_sharpe_at(wf.metrics, 0.0)
