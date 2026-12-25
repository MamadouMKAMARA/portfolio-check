"""Comparer deux Sharpe sur les mêmes jours : test et écart minimal détectable.

Test de Jobson-Korkie (1981) corrigé par Memmel (2003) : pour deux rendements appariés sur T
périodes, de Sharpe par période SR1 et SR2 et de corrélation ρ,
    Var(SR1 − SR2) ≈ (1/T) [ 2 − 2ρ + ½ (SR1² + SR2² − 2 SR1 SR2 ρ²) ].
Hypothèses : rendements i.i.d. gaussiens (les queues épaisses et l'autocorrélation élargissent
l'erreur réelle) ; Sharpe arithmétique de l'excès sur `rf`, pas le Sharpe géométrique du README.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm


def sharpe_gap_se(sr1: float, sr2: float, rho: float, n_obs: int) -> float:
    """Erreur-type de SR1 − SR2 (par période), formule de Memmel."""
    v = 2 - 2 * rho + 0.5 * (sr1**2 + sr2**2 - 2 * sr1 * sr2 * rho**2)
    return math.sqrt(v / n_obs)


def compare_sharpe(r1: pd.Series, r2: pd.Series, *, periods_per_year: int, rf_annual: float = 0.0,
                   alpha: float = 0.05, power: float = 0.8) -> dict:
    """Écart de Sharpe annualisé, p-value bilatérale, écart minimal détectable et verdict.

    L'écart minimal détectable (MDE) est (z_{1−α/2} + z_{puissance}) × erreur-type, annualisé,
    l'erreur-type étant évaluée aux Sharpe et à la corrélation observés.
    """
    both = pd.concat([r1, r2], axis=1, join="inner").dropna()
    if len(both) < 3:
        raise ValueError("compare_sharpe : au moins 3 jours communs sont nécessaires.")
    x = both.to_numpy(float) - rf_annual / periods_per_year
    sd = x.std(axis=0, ddof=1)
    if (sd == 0).any():
        raise ValueError("compare_sharpe : variance nulle sur une des deux séries.")
    sr = x.mean(axis=0) / sd
    rho = float(np.corrcoef(x[:, 0], x[:, 1])[0, 1])
    n = len(x)
    se = sharpe_gap_se(sr[0], sr[1], rho, n)
    ann = math.sqrt(periods_per_year)
    gap = float(sr[0] - sr[1])
    z = gap / se
    p = float(2 * (1 - norm.cdf(abs(z))))
    mde = float((norm.ppf(1 - alpha / 2) + norm.ppf(power)) * se * ann)
    can = p < alpha
    verdict = (f"Écart de Sharpe observé {gap * ann:+.2f} sur {n} jours (p = {p:.3f}) : "
               + ("on peut conclure à une différence" if can else "on ne peut pas conclure")
               + f". Écart minimal détectable (α = {alpha:g}, puissance {power:g}) : "
               f"{mde:.2f}.")
    return {"gap": gap * ann, "se": se * ann, "z": float(z), "p_value": p, "mde": mde,
            "rho": rho, "n_obs": n, "can_conclude": bool(can), "verdict": verdict}
