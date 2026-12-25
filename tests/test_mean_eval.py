"""`portfolio_lab/mean_eval.py` (test_pipeline.py §10, partie évaluation de μ)."""

from __future__ import annotations

import portfolio_lab as pl

COLUMNS = ["rmse", "mae", "wmape", "pearson", "IC", "hit_rate", "realized_vol"]


def test_spearman_ic_and_rmse_trivial_cases() -> None:
    assert abs(pl.spearman_ic([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]) - 1.0) < 1e-9
    assert pl.rmse_mean([0.0, 0.0], [0.0, 0.0]) == 0.0


def test_rolling_mean_eval(rets_full) -> None:
    me = pl.rolling_mean_eval(rets_full, pl.SampleMean(), window=252, step=21)
    for col in COLUMNS:
        assert col in me.columns, col
    assert len(me) > 0
    assert me["IC"].dropna().between(-1, 1).all()


def test_mean_eval_summary_and_window_sensitivity(rets_full) -> None:
    ms = pl.mean_eval_summary(
        rets_full,
        {
            "sample": pl.SampleMean(),
            "rolling": pl.RollingMean(63),
            "ewma": pl.EWMAMean(0.94),
            "js": pl.JamesSteinMean(),
            "pca": pl.PCAFactorMean(3),
        },
        window=252, step=21,
    )
    assert ms.shape[0] == 5 and "IC" in ms.columns
    ws = pl.window_sensitivity(rets_full, pl.EWMAMean(0.94), [126, 252], step=21)
    assert list(ws.index) == [126, 252]
