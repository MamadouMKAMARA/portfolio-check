"""« Peut-on conclure ? » : écart de Sharpe observé, écart minimal détectable et verdict.

Fonctions pures. Test de Jobson-Korkie corrigé par Memmel, voir
`portfolio_lab/sharpe_test.py` ; le MDE suit `scripts/mde_readme.py`.
"""
from __future__ import annotations

import pandas as pd

from portfolio_lab.sharpe_test import compare_sharpe

TITRES_EXCLUS = ("AMCR", "SW")  # cours recopiés avant leur cotation américaine (B-049)

LIMITES = (
    "Test sous hypothèse de rendements i.i.d. gaussiens (queues épaisses et autocorrélation "
    "élargissent l'erreur réelle).",
    "Sharpe arithmétique avec rf = 0, différent du Sharpe géométrique publié dans le README ; "
    "les stratégies de cette page ne sont pas celles du README.",
    "MDE 13 à 19 % trop optimiste par rapport au bootstrap par blocs, mesuré sur les "
    "stratégies du README (verif_A).",
    "Poids sans anticipation ; univers choisi sur tout l'historique (biais de survie commun "
    "aux 3 stratégies) ; rééquilibrage quotidien sans coûts.",
    "AMCR et SW exclus : leurs cours d'avant leur cotation américaine sont recopiés, donc sans "
    "variation, ce qui faussait surtout l'inverse volatilité.",
)


def peut_on_conclure(r1: pd.Series, r2: pd.Series, *, periods_per_year: int = 252,
                     rf_annual: float = 0.0, alpha: float = 0.05, power: float = 0.8) -> dict:
    """Écart de Sharpe annualisé (r1 − r2), MDE et verdict en français, sur jours communs."""
    out = compare_sharpe(r1, r2, periods_per_year=periods_per_year, rf_annual=rf_annual,
                         alpha=alpha, power=power)
    out["verdict_court"] = "on peut conclure" if out["can_conclude"] else "on ne peut pas conclure"
    out["limites"] = LIMITES
    return out


def preparer_prix(prices: pd.DataFrame, min_seances: int = 3000) -> pd.DataFrame:
    """Prix sans `TITRES_EXCLUS` ni titres de moins de `min_seances` cours, trous reportés."""
    gardes = prices.drop(columns=list(TITRES_EXCLUS), errors="ignore")
    return gardes.dropna(axis=1, thresh=min_seances).ffill()


def strategies_simples(prices: pd.DataFrame, window: int = 60) -> dict[str, pd.Series]:
    """Trois stratégies sans anticipation (poids calculés la veille), rebalancées chaque jour."""
    rets = prices.pct_change(fill_method=None).iloc[1:]
    vol = rets.rolling(window).std().shift(1)
    ok = vol.notna().all(axis=1)
    rets, vol = rets[ok], vol[ok]
    inv = 1 / vol
    calm = vol.rank(axis=1) <= vol.shape[1] / 2
    return {
        "1/N": rets.mean(axis=1),
        f"Inverse volatilité ({window} j)": (rets * inv.div(inv.sum(axis=1), axis=0)).sum(axis=1),
        f"Moitié la moins volatile ({window} j)": rets.where(calm).mean(axis=1),
    }
