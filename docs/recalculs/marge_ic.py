"""Marge d'erreur de l'IC cité dans le README : ± 1,96 × écart-type / racine(nombre de fenêtres).

Usage, depuis la racine du dépôt (hors ligne, quelques secondes) :
    python docs/recalculs/marge_ic.py [racine qui contient data_cache/]
Mêmes prix et mêmes réglages que `scripts/recalcul_readme.py`, univers μ, après B-039. Suppose des
fenêtres indépendantes : les détentions ne se chevauchent pas, les estimations si.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

import recalcul_readme as recalcul  # noqa: E402

import portfolio_lab as pl  # noqa: E402

SNAPSHOT = "yfinance_2026-12-23"


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO
    inputs = recalcul.load_inputs(SNAPSHOT, root, 20, set())
    prices = pl.clean_prices(inputs["raw"][inputs["tickers"]["mu"]])
    returns = pl.compute_returns(prices, "simple", drop="all")
    print("| Estimateur | IC | Marge (95 %) | Fenêtres |\n|---|---:|---:|---:|")
    for name, estimator in recalcul.MEANS.items():
        ic = pl.rolling_mean_eval(returns, estimator, window=recalcul.WINDOW,
                                  step=recalcul.STEP)["IC"].dropna()
        margin = 1.96 * ic.std(ddof=1) / len(ic) ** 0.5
        print(f"| {name} | {ic.mean():+.4f} | ± {margin:.4f} | {len(ic)} |")


if __name__ == "__main__":
    main()
