"""B-039 : effet d'un titre radié que le nettoyage n'écarte plus (limite antérieure, à trancher).

Usage, depuis la racine du dépôt : python docs/recalculs/mesure_titre_radie.py
Hors paquet, hors ligne, données synthétiques, quelques secondes.
"""
import contextlib
import io
import pathlib
import sys
import warnings

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import portfolio_lab as pl  # noqa: E402
from portfolio_lab.backtest import WalkForwardBacktestConfig  # noqa: E402

TITLE, GONE_ROW, W_MAX = "A03", 500, 0.10
COVS = {"Ledoit-Wolf": pl.LedoitWolfCovariance(), "empirique": pl.EmpiricalCovariance(),
        "IEWMA": pl.IEWMACovariance()}  # corrélation constante : refuse un titre figé depuis B-046


def main() -> None:
    warnings.filterwarnings("ignore")
    table = pd.DataFrame({"sector": ["a"] * 10 + ["b"] * 10}, index=[f"A{i:02d}" for i in range(20)])
    raw = pl.make_synthetic_prices(table, "2019-01-01", "2022-12-31", seed=7)
    raw.iloc[GONE_ROW:, raw.columns.get_loc(TITLE)] = np.nan
    print("ancienne règle, titre gardé :", TITLE in pl.clean_prices_in_sample(raw).columns)
    prices = pl.clean_prices(raw)
    print("nouvelle règle, titre gardé :", TITLE in prices.columns)

    rows = []
    for name, cov in COVS.items():
        for method, opt, cap in (("A min-variance", pl.CVXPYOptimizer(), W_MAX),
                                 ("A volatilité inverse", pl.InverseVolatilityOptimizer(), 1.0)):
            cfg = pl.ExperimentConfig(cov_estimator=cov, objective="min_variance", optimizer=opt,
                                      w_max=cap, long_only=True, risk_free_annual=0.04)
            with contextlib.redirect_stdout(io.StringIO()):
                res = pl.run_walk_forward(prices, cfg, backtest_config=WalkForwardBacktestConfig(
                    estimation_window=252, holding_period=21, transaction_cost_bps=10.0))
            rows.append((name, method, res.weights_history[TITLE].max(),
                         int(res.history["fallback"].sum()), len(res.weights_history)))
        with contextlib.redirect_stdout(io.StringIO()):
            res = pl.markowitz_walk_forward(prices, pl.make_variant("linear", w_max=W_MAX),
                                            mean_estimator=pl.SampleMean(), cov_estimator=cov,
                                            window=252, step=21)
        rows.append((name, "B linéaire", res.weights_history[TITLE].max(),
                     int(res.history["fallback"].sum()), len(res.weights_history)))
    out = pd.DataFrame(rows, columns=["Σ", "moteur", "poids max du radié", "replis", "fenêtres"])
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
