"""Biais de sélection : Deflated Sharpe Ratio et probabilité de surapprentissage (PBO).

- DSR : Bailey et López de Prado (2014), « The Deflated Sharpe Ratio: Correcting for Selection
  Bias, Backtest Overfitting and Non-Normality », J. Portfolio Management 40(5),
  https://papers.ssrn.com/abstract=2460551. Formule vérifiée le 2026-12-25 sur une
  implémentation publique (https://endgame-ml.readthedocs.io/en/latest/_modules/endgame/utils/sharpe.html)
  et sur la reprise de l'article dans https://arxiv.org/pdf/2611.03985 (l'article original n'est
  lisible qu'en PDF) :
      SR0 = σ_SR [(1−γ) Φ⁻¹(1−1/N) + γ Φ⁻¹(1−1/(N e))]      (γ = Euler-Mascheroni)
      DSR = Φ( (SR̂ − SR0) √(T−1) / √(1 − γ3 SR̂ + (γ4−1)/4 SR̂²) )
  SR̂ par période (non annualisé), γ4 = kurtosis brute (3 pour une loi normale).
- PBO : Bailey, Borwein, López de Prado et Zhu (2017), « The Probability of Backtest
  Overfitting », J. Computational Finance 20(4),
  https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf (CSCV). Le PDF n'a pas pu être lu en
  texte : l'algorithme ci-dessous suit sa description standard (rang relatif ω = rang/(N+1) de la
  meilleure stratégie en échantillon, λ = ln(ω/(1−ω)), PBO = part des combinaisons avec λ ≤ 0).
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import norm

_EULER = 0.5772156649015329


def expected_max_sharpe(n_trials: int, trial_sharpe_std: float) -> float:
    """SR0 : Sharpe (par période) attendu du meilleur de `n_trials` essais sans aucun talent."""
    if n_trials < 1:
        raise ValueError("n_trials doit valoir au moins 1.")
    if n_trials == 1:
        return 0.0
    q1 = norm.ppf(1 - 1 / n_trials)
    q2 = norm.ppf(1 - 1 / (n_trials * math.e))
    return float(trial_sharpe_std * ((1 - _EULER) * q1 + _EULER * q2))


def deflated_sharpe_from_moments(sharpe: float, n_obs: int, skew: float, kurt: float,
                                 n_trials: int, trial_sharpe_std: float) -> float:
    """DSR à partir du Sharpe par période, de T, de l'asymétrie et de la kurtosis brute."""
    sr0 = expected_max_sharpe(n_trials, trial_sharpe_std)
    var = 1.0 - skew * sharpe + (kurt - 1.0) / 4.0 * sharpe**2
    if var <= 0:
        raise ValueError("variance du Sharpe non positive : moments incompatibles.")
    return float(norm.cdf((sharpe - sr0) * math.sqrt(n_obs - 1) / math.sqrt(var)))


def deflated_sharpe_ratio(returns: pd.Series, n_trials: int, trial_sharpe_std: float) -> dict:
    """DSR d'une série de rendements par période, avec ses moments d'échantillon."""
    r = pd.Series(returns).dropna()
    sr = float(r.mean() / r.std(ddof=1))
    skew, kurt = float(r.skew()), float(r.kurtosis()) + 3.0  # pandas : kurtosis en excès
    return {"sharpe_period": sr, "n_obs": len(r), "skew": skew, "kurtosis": kurt,
            "n_trials": n_trials, "sr0": expected_max_sharpe(n_trials, trial_sharpe_std),
            "dsr": deflated_sharpe_from_moments(sr, len(r), skew, kurt, n_trials,
                                                trial_sharpe_std)}


def probability_of_backtest_overfitting(returns: pd.DataFrame, n_blocks: int = 16) -> dict:
    """PBO par CSCV : `returns` est T × N (une colonne par stratégie essayée).

    Les T lignes (tronquées à un multiple de `n_blocks`) forment `n_blocks` blocs ; chaque
    combinaison de `n_blocks/2` blocs sert d'échantillon, le reste de hors échantillon. Mesure :
    Sharpe par période. Renvoie le PBO et les logits λ de toutes les combinaisons.
    """
    if n_blocks < 2 or n_blocks % 2:
        raise ValueError("n_blocks doit être pair et au moins 2.")
    x = np.asarray(returns, float)
    if x.ndim != 2 or x.shape[1] < 2:
        raise ValueError("returns doit avoir au moins 2 stratégies (colonnes).")
    if np.isnan(x).any():
        raise ValueError("returns contient des valeurs manquantes.")
    size = x.shape[0] // n_blocks
    if size < 2:
        raise ValueError("pas assez d'observations pour ce nombre de blocs.")
    x = x[: size * n_blocks].reshape(n_blocks, size, -1)
    s1, s2 = x.sum(axis=1), (x**2).sum(axis=1)  # (blocs, N)
    n = x.shape[2]

    def sharpe(idx):
        cnt = size * len(idx)
        mean = s1[idx].sum(axis=0) / cnt
        var = s2[idx].sum(axis=0) / cnt - mean**2
        return mean / np.sqrt(np.maximum(var, 1e-300))

    logits = []
    all_blocks = set(range(n_blocks))
    for ins in combinations(range(n_blocks), n_blocks // 2):
        oos = sorted(all_blocks - set(ins))
        best = int(np.argmax(sharpe(list(ins))))
        sr_out = sharpe(oos)
        rank = 1 + int((sr_out < sr_out[best]).sum())  # 1 = pire
        omega = rank / (n + 1)
        logits.append(math.log(omega / (1 - omega)))
    logits = np.asarray(logits)
    return {"pbo": float((logits <= 0).mean()), "logits": logits,
            "n_combinations": len(logits), "n_strategies": n, "n_blocks": n_blocks}
