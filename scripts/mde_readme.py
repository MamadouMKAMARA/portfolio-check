"""Écart de Sharpe minimal détectable des stratégies du README contre 1/N (hors ligne).

Rejoue les six stratégies de la partie « strategies » de `recalcul_readme.py` (snapshot local,
même nettoyage « après B-039 », Σ = Ledoit-Wolf, μ = SampleMean), puis applique
`pl.compare_sharpe` (Jobson-Korkie corrigé par Memmel, Sharpe arithmétique de l'excès sur rf).

    python scripts/mde_readme.py --snapshot yfinance_2026-12-23
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

sys.path.insert(0, str(Path(__file__).parent))
import recalcul_readme as rr  # noqa: E402

import portfolio_lab as pl  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", required=True)
    args = parser.parse_args()
    inputs = rr.load_inputs(args.snapshot, rr.REPO, 20, set())
    for universe in ("sigma", "mu"):
        prices = pl.clean_prices(inputs["raw"][inputs["tickers"][universe]])
        base = pl.ExperimentConfig(
            universe=inputs["selectors"][universe], frequency="daily", return_mode="simple",
            cov_estimator=pl.LedoitWolfCovariance(), mean_estimator=rr.MEANS["SampleMean"],
            objective="min_variance", optimizer=pl.CVXPYOptimizer(), long_only=True,
            w_max=rr.W_MAX, risk_free_annual=rr.RF)
        results = rr._backtests(prices, {
            "1/N": replace(base, optimizer=pl.EqualWeightOptimizer()),
            "Variance minimale": base,
            "Parité de risque": replace(base, optimizer=pl.RiskParityOptimizer()),
            "Diversification max": replace(base, optimizer=pl.MaxDiversificationOptimizer()),
            "Mean-Variance (max_utility)": replace(base, objective="max_utility"),
            "Max Sharpe": replace(base, objective="max_sharpe"),
        })
        ref = results["1/N"].history["strategy_return"]
        print(f"\n## {rr.UNIVERSE_LABELS[universe]} ({len(ref)} jours)")
        for name, res in results.items():
            if name == "1/N":
                continue
            out = pl.compare_sharpe(res.history["strategy_return"], ref, periods_per_year=252,
                                    rf_annual=rr.RF)
            print(f"- {name} contre 1/N : écart {out['gap']:+.2f}, MDE {out['mde']:.2f}, "
                  f"p = {out['p_value']:.3f}, ρ = {out['rho']:.2f} : "
                  f"{'conclure' if out['can_conclude'] else 'ne pas conclure'}")


if __name__ == "__main__":
    main()
