"""`portfolio_lab/backtest.py` : régressions des corrections d'audit (test_pipeline.py §8a-c)."""

from __future__ import annotations

import pytest

import portfolio_lab as pl
from portfolio_lab.backtest import WalkForwardBacktestConfig, performance_summary


@pytest.fixture(scope="module")
def wf_rf4(prices, experiment_cfg):
    cfg = WalkForwardBacktestConfig(
        estimation_window=252, holding_period=21, transaction_cost_bps=10.0,
        frequency="daily", risk_free_annual=0.04,
    )
    return pl.run_walk_forward(prices, experiment_cfg, backtest_config=cfg, label="rf4")


def test_sharpe_subtracts_risk_free(wf_rf4) -> None:
    """§8a : Sharpe(rf>0) < Sharpe(rf=0) sur la même série, écart = rf / vol."""
    s_rf0 = performance_summary(wf_rf4.history, 252, rf_annual=0.0)["Sharpe"]
    s_rf4 = performance_summary(wf_rf4.history, 252, rf_annual=0.04)["Sharpe"]
    assert s_rf4 < s_rf0
    vol = wf_rf4.metrics["Vol annualized (%)"] / 100
    assert abs((s_rf0 - s_rf4) - 0.04 / vol) < 1e-6


def test_equal_weight_benchmark_pays_costs(wf_rf4) -> None:
    """§8b : le benchmark 1/N rebalance, donc turnover moyen > 0."""
    assert "Average benchmark turnover" in wf_rf4.metrics.index
    assert wf_rf4.metrics["Average benchmark turnover"] > 0


def test_fallback_count_exposed(wf_rf4) -> None:
    """§8c : le compteur de fallback est exposé."""
    assert "Fallback count" in wf_rf4.metrics.index
    assert int(wf_rf4.metrics["Fallback count"]) >= 0
