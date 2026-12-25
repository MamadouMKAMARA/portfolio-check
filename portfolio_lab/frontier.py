"""Frontière efficiente : résout `target_return` sur une grille de μ cibles."""
from __future__ import annotations

import numpy as np

from .optimizers import portfolio_stats


def _target_grid(mu, mu_lo: float, long_only: bool, n_points: int) -> np.ndarray:
    """Grille de rendements cibles dans [μ_MVP, max μ] quel que soit le signe de μ (B-027).

    La formule historique (``max μ × 0.999`` en long-only, ``× 1.5`` sinon) est conservée
    quand elle est valide, pour ne pas changer les résultats existants. Elle échoue quand
    max μ < 0 (borne supérieure au-dessus de max μ, cible infaisable en long-only) ou
    quand elle tombe sous μ_MVP. Repli : long-only → juste sous max μ ; sinon → au-delà de
    μ_MVP. Si max μ ≤ μ_MVP, la frontière est dégénérée : ``ValueError``.
    """
    mu_max = float(np.max(mu))
    mu_hi = mu_max * (0.999 if long_only else 1.5)
    if mu_lo < mu_hi and (not long_only or mu_hi <= mu_max):
        return np.linspace(mu_lo, mu_hi, n_points)
    if mu_max <= mu_lo:
        raise ValueError(
            f"Frontière dégénérée : max μ ({mu_max:.6g}) <= rendement du MVP ({mu_lo:.6g})."
        )
    if long_only:
        mu_hi = mu_max - 1e-3 * (mu_max - mu_lo)
    else:
        mu_hi = mu_lo + 1.5 * (mu_max - mu_lo)
    return np.linspace(mu_lo, mu_hi, n_points)


def efficient_frontier(mu, Sigma, optimizer, *, rf=0.0, long_only=True,
                       w_max=1.0, n_points=40):
    """Renvoie (vols, rets) le long de la frontière efficiente.

    Lève ``ValueError`` si la frontière est dégénérée (max μ <= rendement du MVP).
    """
    w_mvp = optimizer.solve(mu, Sigma, objective="min_variance", rf=rf,
                            long_only=long_only, w_max=w_max)
    mu_lo = float(w_mvp @ mu)
    grid = _target_grid(mu, mu_lo, long_only, n_points)
    vols, rets = [], []
    for m in grid:
        try:
            w = optimizer.solve(mu, Sigma, objective="target_return", rf=rf,
                                long_only=long_only, w_max=w_max, mu_target=m)
            if w is None:
                continue
            r, v, _ = portfolio_stats(w, mu, Sigma, rf)
            rets.append(r)
            vols.append(v)
        except Exception:
            continue
    return np.array(vols), np.array(rets)


__all__ = ["efficient_frontier"]
