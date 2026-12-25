"""`portfolio_lab/experiment.py` : pipeline in-sample (test_pipeline.py §4)."""

from __future__ import annotations

import numpy as np

import portfolio_lab as pl


def test_run_experiment_with_given_prices(experiment_cfg, constituents, prices) -> None:
    res = pl.run_experiment(experiment_cfg, constituents=constituents, prices=prices)
    summary = res.summary()
    assert summary["objectif"] == "max_sharpe"
    assert summary["N actifs"] == 20
    assert np.isfinite([summary["rendement (%)"], summary["volatilité (%)"], summary["Sharpe"]]).all()
    w = np.asarray(res.weights, dtype=float)
    assert abs(w.sum() - 1) < 1e-4
    assert w.min() > -1e-6 and w.max() <= 0.15 + 1e-6  # long-only, w_max de la config
