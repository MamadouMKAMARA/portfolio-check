"""Calcul des rendements période-sur-période."""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_returns(prices: pd.DataFrame, mode: str = "simple", *,
                    drop: str = "any") -> pd.DataFrame:
    """Rendements période-sur-période.

    mode="simple" : (P_t / P_{t-1}) - 1      (composables par produit)
    mode="log"    : ln(P_t / P_{t-1})        (additifs dans le temps)

    drop="any" (défaut) : panneau rectangulaire, pour l'usage en échantillon. L'historique
    commence au dernier titre introduit.
    drop="all" : garde les NaN par titre ; à utiliser hors échantillon, où le choix des titres
    se fait par fenêtre (B-039).
    """
    if drop not in ("any", "all"):
        raise ValueError(f"drop inconnu : {drop!r} (attendu 'any' ou 'all')")
    if mode == "simple":
        return prices.pct_change().dropna(how=drop)
    if mode == "log":
        return np.log(prices / prices.shift(1)).dropna(how=drop)
    raise ValueError(f"mode inconnu : {mode!r} (attendu 'simple' ou 'log')")


__all__ = ["compute_returns"]
