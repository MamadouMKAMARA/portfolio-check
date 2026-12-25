"""Contrôle indépendant des méthodes de portefeuille et du classement publié dans le README.

Usage, depuis la racine du dépôt (hors ligne, une à deux minutes par partie) :
    python docs/recalculs/verif_methodes.py sigma|mu|hasard [racine qui contient data_cache/]
`sigma` = univers A du README, `mu` = univers B, `hasard` = sous-univers tirés au hasard.

1. Formules : les poids du paquet, à chaque fenêtre, contre une résolution écrite autrement.
2. Biais : poids remis à la cible chaque jour (ancienne convention) contre poids dérivants (le
   moteur depuis B-056), taux sans risque, titres tardifs.
3. Hasard : intervalle à 95 % de l'écart de Sharpe avec 1/N (bootstrap par blocs apparié).
4. Titres : contribution des premiers titres ; sous-univers tirés au hasard.
"""
import sys
import warnings
from dataclasses import replace
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
warnings.filterwarnings("ignore")

import cvxpy as cp  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import recalcul_readme as rc  # noqa: E402

import portfolio_lab as pl  # noqa: E402

SNAPSHOT, W, H, CAP = "yfinance_2026-12-23", rc.WINDOW, rc.STEP, rc.W_MAX
NAMES = {"1/N": "ew", "Variance minimale": "mv", "Parité de risque": "rp",
         "Diversification max": "md", "Max Sharpe": "ms", "Mean-Variance": "mu"}


# ------------------------------------------------------------- formules indépendantes
def erc(S, tol=1e-12):
    """Parité de risque : descente par coordonnées sur min ½xᵀΣx − Σ ln(x)/N, puis x/Σx."""
    n = len(S)
    x = 1 / np.sqrt(np.diag(S)) / np.sqrt(n)
    for _ in range(5000):
        old = x.copy()
        for i in range(n):
            b = S[i] @ x - S[i, i] * x[i]
            x[i] = (-b + np.sqrt(b * b + 4 * S[i, i] / n)) / (2 * S[i, i])
        if np.abs(x - old).max() < tol:
            break
    return x / x.sum()


def quadratic(S, a=None):
    """a=None : variance minimale. Sinon min yᵀΣy sous aᵀy = 1 (ratio aᵀw/√wᵀΣw maximal)."""
    s = 1 / np.mean(np.diag(S))
    y = cp.Variable(len(S), nonneg=True)
    total = cp.sum(y)
    cons = [y <= CAP * total, (total == 1) if a is None else (a @ y == 1)]
    cp.Problem(cp.Minimize(cp.quad_form(y, cp.psd_wrap(s * S))), cons).solve(solver="CLARABEL")
    return y.value / y.value.sum()


def risk_spread(w, S):
    """Contributions au risque : (max − min) / moyenne. Zéro pour une parité parfaite."""
    c = w * (S @ w)
    return (c.max() - c.min()) / c.mean()


# ------------------------------------------------------------------ détention et mesures
def hold(rets, weights, drift):
    """Rendements nets. drift=True : poids laissés libres 21 séances, rotation contre les poids
    dérivés (DeMiguel et al. 2009), comme le moteur depuis B-056. drift=False : ancienne
    convention du moteur, poids remis à la cible chaque jour sans échange compté."""
    out, prev, turnover = [], pd.Series(dtype=float), []
    dates = list(weights.index) + [None]
    for d, nxt in zip(dates[:-1], dates[1:]):
        w = weights.loc[d].dropna()
        block = rets.loc[d:nxt].iloc[:-1] if nxt is not None else rets.loc[d:]
        block = block[w.index].fillna(0.0)
        t = float(w.reindex(w.index.union(prev.index)).fillna(0)
                  .sub(prev.reindex(w.index.union(prev.index)).fillna(0)).abs().sum())
        if drift:
            value = (1 + block).cumprod() @ w
            r = value / value.shift(1).fillna(1.0) - 1
            prev = (1 + block).prod() * w
            prev = prev / prev.sum()
        else:
            r, prev = block @ w, w
        r.iloc[0] -= t * rc.COST_BPS / 1e4
        out.append(r)
        turnover.append(t)
    return pd.concat(out), float(np.mean(turnover[1:]))


def stats(r, rf=rc.RF):
    cagr = (1 + r).prod() ** (252 / len(r)) - 1
    vol = r.std(ddof=1) * 252 ** 0.5
    return cagr, vol, (cagr - rf) / vol


def bootstrap(r, base, n=4000, block=21, seed=42):
    """Écart de Sharpe (même définition que le README) : intervalle à 95 %, blocs circulaires."""
    rng = np.random.default_rng(seed)
    a, b = np.log1p(r.to_numpy()), np.log1p(base.to_numpy())
    x, z = r.to_numpy(), base.to_numpy()
    T, k = len(x), int(np.ceil(len(x) / block))
    diff = np.empty(n)
    for i in range(n):
        idx = ((rng.integers(0, T, k)[:, None] + np.arange(block)).ravel()[:T]) % T
        s = [(np.exp(g[idx].mean() * 252) - 1 - rc.RF) / (v[idx].std(ddof=1) * 252 ** 0.5)
             for g, v in ((a, x), (b, z))]
        diff[i] = s[0] - s[1]
    return np.percentile(diff, [2.5, 97.5]), float((diff <= 0).mean())


def weights_of(prices, names=NAMES):
    base = pl.ExperimentConfig(
        frequency="daily", return_mode="simple", cov_estimator=pl.LedoitWolfCovariance(),
        mean_estimator=pl.SampleMean(), objective="min_variance", optimizer=pl.CVXPYOptimizer(),
        long_only=True, w_max=CAP, risk_free_annual=rc.RF)
    v = {"1/N": replace(base, optimizer=pl.EqualWeightOptimizer()), "Variance minimale": base,
         "Parité de risque": replace(base, optimizer=pl.RiskParityOptimizer()),
         "Parité exacte": replace(base, optimizer=ExactRiskParity()),
         "Diversification max": replace(base, optimizer=pl.MaxDiversificationOptimizer()),
         "Max Sharpe": replace(base, objective="max_sharpe"),
         "Mean-Variance": replace(base, objective="max_utility")}
    res = rc._backtests(prices, {k: v[k] for k in names})
    return {k: r.weights_history for k, r in res.items()}, res


class ExactRiskParity(pl.RiskParityOptimizer):
    def solve(self, mu, Sigma, **_):
        return erc(np.asarray(Sigma))


def random_universes(raw, count=12, size=40):
    rng, gaps = np.random.default_rng(42), []
    for _ in range(count):
        pick = sorted(rng.choice(raw.columns, size, replace=False))
        _, res = weights_of(pl.clean_prices(raw[pick]), ["1/N", "Diversification max"])
        gaps.append(res["Diversification max"].metrics["Sharpe"] - res["1/N"].metrics["Sharpe"])
    print(f"# Sous-univers au hasard\n\n{count} tirages de {size} titres parmi {raw.shape[1]} : "
          f"diversification max > 1/N dans {sum(g > 0 for g in gaps)}/{count}, écart de Sharpe de "
          f"{min(gaps):+.2f} à {max(gaps):+.2f}, moyenne {np.mean(gaps):+.2f}")


def main() -> None:
    universe = sys.argv[1]
    root = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO
    inputs = rc.load_inputs(SNAPSHOT, root, 20, set())
    if universe == "hasard":
        return random_universes(inputs["raw"])
    raw = inputs["raw"][inputs["tickers"][universe]]
    prices = pl.clean_prices(raw)
    rets = pl.compute_returns(prices, "simple", drop="all")
    weights, results = weights_of(prices)

    print(f"# Univers {universe}\n\n## 1. Formules : paquet contre résolution indépendante")
    gap = {k: [] for k in ("mv", "rp", "md")}
    spread, invol = [], []
    for d in weights["1/N"].index:
        pos = rets.index.get_loc(d)
        train = rets.iloc[pos - W:pos].dropna(axis=1)
        S = pl.LedoitWolfCovariance().estimate(train).to_numpy() * 252
        ref = {"mv": quadratic(S), "rp": erc(S), "md": quadratic(S, np.sqrt(np.diag(S)))}
        for name, k in (("Variance minimale", "mv"), ("Parité de risque", "rp"),
                        ("Diversification max", "md")):
            w = weights[name].loc[d].reindex(train.columns).to_numpy()
            gap[k].append(np.abs(w - ref[k]).sum())
            if k == "rp":
                spread.append((risk_spread(w, S), risk_spread(ref[k], S)))
                iv = 1 / np.sqrt(np.diag(S))
                invol.append(np.abs(w - iv / iv.sum()).sum())
    for k, name in (("mv", "Variance minimale"), ("rp", "Parité de risque"),
                    ("md", "Diversification max")):
        print(f"- {name} : écart L1 moyen {np.mean(gap[k]):.1e}, max {np.max(gap[k]):.1e}")
    spread = np.array(spread)
    print(f"- Parité de risque, (max − min)/moyenne des contributions : paquet {spread[:, 0].mean():.4f} "
          f"(max {spread[:, 0].max():.4f}), référence {spread[:, 1].max():.1e}")

    exact = weights_of(prices, ["Parité exacte"])[1]["Parité exacte"].metrics["Sharpe"]
    print(f"- Sharpe de la parité de risque : paquet {results['Parité de risque'].metrics['Sharpe']:.4f}, "
          f"résolution exacte {exact:.4f}")

    print("\n## 2. Poids dérivants et taux sans risque")
    rows, series = {}, {}
    for k, w in weights.items():
        constant, t0 = hold(rets, w, drift=False)
        real, t1 = hold(rets, w, drift=True)
        engine = results[k].history["strategy_return"]
        assert np.allclose(real, engine, rtol=0, atol=1e-12), k
        series[k] = engine
        rows[k] = {"Sharpe, poids constants": stats(constant)[2],
                   "Sharpe, moteur (dérive)": stats(engine)[2],
                   "rotation, poids constants": t0, "rotation, moteur (dérive)": t1,
                   **{f"Sharpe rf {rf:.0%}": stats(engine, rf)[2] for rf in (0.0, 0.02)}}
    print(rc.markdown_table(pd.DataFrame(rows).T.map(lambda v: f"{v:.3f}"), "Stratégie"))

    print("\n## 3. Écart de Sharpe avec 1/N")
    rows = {}
    for k, r in series.items():
        if k != "1/N":
            (lo, hi), p = bootstrap(r, series["1/N"])
            rows[k] = {"écart": f"{stats(r)[2] - stats(series['1/N'])[2]:+.3f}",
                       "intervalle 95 %": f"[{lo:+.2f} ; {hi:+.2f}]", "part ≤ 0": f"{p:.0%}"}
    print(rc.markdown_table(pd.DataFrame(rows).T, "Stratégie"))
    halves = {}
    for k, r in series.items():
        mid = pd.Timestamp("2019-07-01")
        halves[k] = {"2013 – mi-2019": f"{stats(r[r.index < mid])[2]:.2f}",
                     "mi-2019 – 2025": f"{stats(r[r.index >= mid])[2]:.2f}"}
    print("\n" + rc.markdown_table(pd.DataFrame(halves).T, "Sharpe par moitié"))

    print("\n## 4. Titres")
    old = prices.columns[prices.iloc[0].notna()]
    _, res = weights_of(prices[old], ["1/N", "Variance minimale", "Parité de risque",
                                      "Diversification max"])
    print("- Sans les titres tardifs, même calendrier : " + ", ".join(
        f"{k} {r.metrics['Sharpe']:.2f}" for k, r in res.items()))
    for k in ("1/N", "Diversification max"):
        w = weights[k].reindex(rets.index).ffill().fillna(0.0)
        c = (w * rets.fillna(0.0)).sum().sort_values(ascending=False)
        print(f"- {k}, part des 5 premiers titres dans la somme des rendements (poids cibles) : "
              f"{c.head(5).sum() / c.sum():.0%} ({', '.join(c.head(5).index)})")


if __name__ == "__main__":
    main()
