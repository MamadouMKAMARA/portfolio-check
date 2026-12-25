"""test2.py — Comparaison pypfopt (bibliothèque externe) vs portfolio_lab (notre implémentation).

test.py utilise pypfopt pour calculer les poids.
test2.py calcule les mêmes stratégies avec portfolio_lab, puis compare côte à côte :
  - les poids obtenus
  - la performance OOS (2021-2025)

Stratégies comparées :
  A. Moyenne-Variance (max Sharpe)
       pypfopt  : EfficientFrontier(mu, sample_cov).max_sharpe()
       pl       : SampleMean + EmpiricalCovariance + CVXPYOptimizer(max_sharpe)

  B. Ledoit-Wolf + max Sharpe
       pypfopt  : EfficientFrontier(mu_ema, ledoit_wolf_cov).max_sharpe()
       pl       : EWMAMean + LedoitWolfCovariance + CVXPYOptimizer(max_sharpe)

  C. Black-Litterman (vues absolues identiques à test.py)
       pypfopt  : BlackLittermanModel → EfficientFrontier.max_sharpe()
       pl       : BlackLittermanMean + LedoitWolfCovariance + CVXPYOptimizer(max_sharpe)

Protocole OOS identique à test.py : train 2010-2020 / test 2021-2025.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

# ── portfolio_lab (notre implémentation) ──────────────────────────────────────
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
import portfolio_lab as pl

# ── pypfopt (bibliothèque externe — reprise de test.py) ──────────────────────
from pypfopt import EfficientFrontier, risk_models, expected_returns
from pypfopt import black_litterman, BlackLittermanModel


# =============================================================================
# PARAMÈTRES (identiques à test.py)
# =============================================================================
TICKERS = ["AAPL", "MSFT", "AMZN", "GOOGL", "META"]
MCAPS   = {"AAPL": 3000, "MSFT": 3000, "AMZN": 1500, "GOOGL": 2000, "META": 1200}
VIEWS   = {"AMZN": 0.20, "MSFT": 0.15, "AAPL": 0.10, "GOOGL": 0.08, "META": 0.05}
DELTA   = 2.5
TAU     = 0.05
RF      = 0.02     # taux sans risque annuel (test.py n'appliquait pas de rf — on le rend explicite)


# =============================================================================
# 1. TÉLÉCHARGEMENT (identique à test.py)
# =============================================================================
print("Téléchargement des données...")
data          = yf.download(TICKERS, start="2010-01-01", end="2025-01-01",
                            auto_adjust=True, progress=False)["Close"][TICKERS]
train_data    = data.loc["2010-01-01":"2020-12-31"]
test_data     = data.loc["2021-01-01":"2025-01-01"]
train_returns = train_data.pct_change().dropna()
test_returns  = test_data.pct_change().dropna()

n_assets = len(TICKERS)
print(f"Train : {train_returns.index[0].date()} → {train_returns.index[-1].date()} "
      f"({len(train_returns)} jours)")
print(f"Test  : {test_returns.index[0].date()} → {test_returns.index[-1].date()} "
      f"({len(test_returns)} jours)\n")


# =============================================================================
# 2. CALCUL DES POIDS — SUR TRAIN_DATA
# =============================================================================
print("Calcul des allocations basées sur la période 2010-2020...\n")

# Référence 1/N
weights_1n = pd.Series(1.0 / n_assets, index=TICKERS)

# ── A. Moyenne-Variance ──────────────────────────────────────────────────────

# pypfopt (reprise de test.py)
mu_pf = expected_returns.mean_historical_return(train_data)
S_pf  = risk_models.sample_cov(train_data)
ef    = EfficientFrontier(mu_pf, S_pf)
try:
    ef.max_sharpe(risk_free_rate=RF)
    weights_mv_pypfopt = pd.Series(ef.clean_weights())
except Exception:
    weights_mv_pypfopt = weights_1n.copy()
    print("[pypfopt] Moyenne-Variance infaisable → fallback 1/N")

# portfolio_lab
mu_pl_mv      = pl.SampleMean().estimate(train_returns) * 252          # annualisé
Sigma_pl_emp  = pl.EmpiricalCovariance().estimate(train_returns).values * 252
try:
    w_raw = pl.CVXPYOptimizer().solve(
        mu_pl_mv / 252, Sigma_pl_emp / 252,        # optimizer reçoit des valeurs par période
        objective="max_sharpe", rf=RF / 252,
        long_only=True, w_max=1.0)
    weights_mv_pl = pd.Series(np.array(w_raw), index=TICKERS)
except Exception as e:
    weights_mv_pl = weights_1n.copy()
    print(f"[portfolio_lab] Moyenne-Variance infaisable ({e}) → fallback 1/N")

# ── B. Ledoit-Wolf ───────────────────────────────────────────────────────────

# pypfopt (reprise de test.py — EMA μ + Ledoit-Wolf Σ)
mu_ema_pf = expected_returns.ema_historical_return(train_data)
S_lw_pf   = risk_models.CovarianceShrinkage(train_data).ledoit_wolf()
ef_lw     = EfficientFrontier(mu_ema_pf, S_lw_pf)
ef_lw.max_sharpe(risk_free_rate=RF)
weights_lw_pypfopt = pd.Series(ef_lw.clean_weights())

# portfolio_lab (EWMAMean + LedoitWolfCovariance)
mu_pl_lw     = pl.EWMAMean().estimate(train_returns) * 252
Sigma_pl_lw  = pl.LedoitWolfCovariance().estimate(train_returns).values * 252
try:
    w_raw = pl.CVXPYOptimizer().solve(
        mu_pl_lw / 252, Sigma_pl_lw / 252,
        objective="max_sharpe", rf=RF / 252,
        long_only=True, w_max=1.0)
    weights_lw_pl = pd.Series(np.array(w_raw), index=TICKERS)
except Exception as e:
    weights_lw_pl = weights_1n.copy()
    print(f"[portfolio_lab] Ledoit-Wolf infaisable ({e}) → fallback 1/N")

# ── C. Black-Litterman ───────────────────────────────────────────────────────

# pypfopt (reprise de test.py)
market_prior_pf  = black_litterman.market_implied_prior_returns(MCAPS, DELTA, S_lw_pf)
bl_model_pf      = BlackLittermanModel(S_lw_pf, pi=market_prior_pf,
                                       absolute_views=VIEWS, tau=TAU)
ef_bl_pf         = EfficientFrontier(bl_model_pf.bl_returns(), bl_model_pf.bl_cov())
ef_bl_pf.max_sharpe(risk_free_rate=RF)
weights_bl_pypfopt = pd.Series(ef_bl_pf.clean_weights())

# portfolio_lab : BlackLittermanMean (notre implémentation) + LedoitWolfCovariance
bl_estimator = pl.BlackLittermanMean(
    mcaps=MCAPS, views=VIEWS, delta=DELTA, tau=TAU, periods_per_year=252)
mu_bl_pl    = bl_estimator.estimate(train_returns)          # par période
Sigma_bl_pl = pl.LedoitWolfCovariance().estimate(train_returns).values
try:
    w_raw = pl.CVXPYOptimizer().solve(
        mu_bl_pl, Sigma_bl_pl,
        objective="max_sharpe", rf=RF / 252,
        long_only=True, w_max=1.0)
    weights_bl_pl = pd.Series(np.array(w_raw), index=TICKERS)
except Exception as e:
    weights_bl_pl = weights_1n.copy()
    print(f"[portfolio_lab] Black-Litterman infaisable ({e}) → fallback 1/N")


# =============================================================================
# 3. AFFICHAGE DES POIDS
# =============================================================================
print("─" * 60)
print("POIDS CALCULÉS — COMPARAISON pypfopt vs portfolio_lab")
print("─" * 60)

def show_weights(title, w_pf, w_pl):
    df = pd.DataFrame({
        "pypfopt":        w_pf.round(4),
        "portfolio_lab":  w_pl.round(4),
        "Δ (pl − pf)":   (w_pl - w_pf).round(4),
    })
    print(f"\n{title}")
    print(df.to_string())

show_weights("A. Moyenne-Variance (max Sharpe)", weights_mv_pypfopt, weights_mv_pl)
show_weights("B. Ledoit-Wolf + max Sharpe",      weights_lw_pypfopt, weights_lw_pl)
show_weights("C. Black-Litterman + max Sharpe",  weights_bl_pypfopt, weights_bl_pl)


# =============================================================================
# 4. SIMULATION OOS (TEST 2021-2025)
# =============================================================================
all_weights = {
    "1/N (ref)":          weights_1n,
    "MV — pypfopt":       weights_mv_pypfopt,
    "MV — portfolio_lab": weights_mv_pl,
    "LW — pypfopt":       weights_lw_pypfopt,
    "LW — portfolio_lab": weights_lw_pl,
    "BL — pypfopt":       weights_bl_pypfopt,
    "BL — portfolio_lab": weights_bl_pl,
}

portfolio_returns = pd.DataFrame({
    name: test_returns.mul(w.reindex(test_returns.columns).fillna(0)).sum(axis=1)
    for name, w in all_weights.items()
})
cumulative_returns = (1 + portfolio_returns).cumprod()


# =============================================================================
# 5. MÉTRIQUES DE PERFORMANCE OOS
# =============================================================================
def perf_metrics(returns_series: pd.Series, rf_annual: float = RF) -> dict:
    """CAGR, Vol, Sharpe net de rf, MaxDD, Total Return."""
    r     = returns_series.dropna()
    nav   = (1 + r).cumprod()
    years = len(r) / 252
    cagr  = nav.iloc[-1] ** (1 / years) - 1
    vol   = r.std() * np.sqrt(252)
    sharpe = (cagr - rf_annual) / vol if vol > 1e-9 else float("nan")
    dd     = (nav - nav.cummax()) / nav.cummax()
    return {
        "CAGR (%)":      round(cagr * 100, 2),
        "Vol (%)":       round(vol  * 100, 2),
        "Sharpe":        round(sharpe, 3),
        "Max DD (%)":    round(dd.min() * 100, 2),
        "Total ret (%)": round((nav.iloc[-1] - 1) * 100, 2),
    }

print()
print("─" * 60)
print("RÉSULTATS OOS 2021-2025")
print("─" * 60)
perf_df = pd.DataFrame({name: perf_metrics(portfolio_returns[name])
                        for name in portfolio_returns.columns}).T
print(perf_df.to_string())


# =============================================================================
# 6. GRAPHIQUE — NAV + POIDS
# =============================================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("OOS 2021-2025 : pypfopt vs portfolio_lab — mêmes stratégies",
             fontsize=13, fontweight="bold")

groups = [
    ("A — Moyenne-Variance",  ["1/N (ref)", "MV — pypfopt",  "MV — portfolio_lab"]),
    ("B — Ledoit-Wolf",       ["1/N (ref)", "LW — pypfopt",  "LW — portfolio_lab"]),
    ("C — Black-Litterman",   ["1/N (ref)", "BL — pypfopt",  "BL — portfolio_lab"]),
]
style = {
    "1/N (ref)":          ("blue",   "--", 1.5),
    "MV — pypfopt":       ("red",    "-",  2.0),
    "MV — portfolio_lab": ("green",  "-",  2.0),
    "LW — pypfopt":       ("red",    "-",  2.0),
    "LW — portfolio_lab": ("green",  "-",  2.0),
    "BL — pypfopt":       ("red",    "-",  2.0),
    "BL — portfolio_lab": ("green",  "-",  2.0),
}

for ax, (title, names) in zip(axes, groups):
    for name in names:
        color, ls, lw = style[name]
        nav = cumulative_returns[name]
        ax.plot(nav.index, nav.values, label=name, color=color, linestyle=ls, lw=lw)
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylabel("NAV (base 1)")
    ax.tick_params(axis="x", labelrotation=30)

plt.tight_layout()
out_path = os.path.join(os.path.dirname(__file__), "test2_results.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nGraphique sauvegardé : {out_path}")
plt.show()

print()
print("─" * 60)
print("LÉGENDE")
print("  rouge  = pypfopt (bibliothèque externe)")
print("  vert   = portfolio_lab (notre implémentation)")
print("  bleu   = 1/N (référence naïve)")
print()
print("Σ pypfopt    utilise la moyenne EMА pour μ (B/C)")
print("Σ portfolio_lab utilise la moyenne empirique pour μ (B/C)")
print("  → les écarts de Sharpe reflètent principalement cette différence de μ")
print("─" * 60)
