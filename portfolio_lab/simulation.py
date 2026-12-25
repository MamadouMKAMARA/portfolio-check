"""Simulation d'un portefeuille par bootstrap de blocs de rendements joints (B-045).

On retire au hasard des BLOCS de dates consécutives de l'historique, tous les actifs ensemble :
les corrélations du jour sont conservées, et la dépendance dans le temps l'est à l'intérieur d'un
bloc. Le bloc est circulaire (la fin de l'historique est suivie de son début), donc chaque date a
la même probabilité ; même convention que `docs/recalculs/verif_methodes.py`.

Ce n'est PAS une prévision. Par défaut, la moyenne passée de chaque actif est retirée
(`recenter=True`) : μ est imprévisible, et la moyenne de titres choisis parmi les survivants
ferait passer une hausse passée pour une promesse. Reste une dispersion des pertes, à historique
donné. Une crise absente de l'historique n'apparaît dans aucune trajectoire.

La détention suit le moteur `walk_forward` (quantités fixes entre deux rebalancements, rotation
contre les poids dérivés, frais retirés du premier jour) ; un test repasse des trajectoires dans
`run_windows` pour le vérifier. Fiche : `docs/tickets/B-045-simulation-stress.md`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .metrics import conditional_var, value_at_risk
from .walk_forward import _NO_TRADE

BLOCK_LENGTH = 21     # un mois de séances, comme `verif_methodes.py`
_CHUNK = 500          # trajectoires calculées à la fois : borne la mémoire, sans effet sur le résultat
_MIN_TAIL = 10        # trajectoires au moins dans la part `alpha` des pires cas
_Z95 = 1.959963984540054


def _is_int(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def block_indices(n_obs: int, horizon: int, n_paths: int, *, block_length: int = BLOCK_LENGTH,
                  seed: int = 42) -> np.ndarray:
    """Numéros de lignes tirés, `(n_paths, horizon)`, par blocs circulaires de longueur fixe.

    Le dernier bloc est coupé à l'horizon. `block_length=1` redonne le tirage i.i.d.
    """
    for name, value in (("horizon", horizon), ("n_paths", n_paths), ("block_length", block_length)):
        if not _is_int(value) or value < 1:
            raise ValueError(f"{name} doit être un entier ≥ 1, obtenu {value!r}")
    if block_length > n_obs:
        raise ValueError(f"block_length={block_length} dépasse l'historique ({n_obs} lignes)")
    n_blocks = -(-horizon // block_length)
    starts = np.random.default_rng(seed).integers(0, n_obs, (n_paths, n_blocks))
    drawn = (starts[:, :, None] + np.arange(block_length)) % n_obs
    return drawn.reshape(n_paths, -1)[:, :horizon]


def recenter_returns(returns: pd.DataFrame) -> pd.DataFrame:
    """Rendements dont la moyenne arithmétique vaut 0 par actif ; covariance inchangée."""
    return returns - returns.mean()


def check_panel(data: pd.DataFrame) -> None:
    """Erreur si des titres sont en double, ou les dates en double ou non triées."""
    if data.columns.has_duplicates:
        raise ValueError("données : titres en double")
    if data.empty or data.index.has_duplicates or not data.index.is_monotonic_increasing:
        raise ValueError("données : dates absentes, en double ou non triées")


def _refuse_total_loss(panel: pd.DataFrame, hint: str) -> None:
    bad = panel.columns[(panel < -1.0).any()]
    if len(bad):
        raise ValueError(f"rendement sous −100 % : {', '.join(map(str, bad))}{hint}")


def check_weights(weights: pd.Series, columns: pd.Index) -> pd.Series:
    """Poids cibles en flottants ; erreur s'ils sont vides, en double, non finis ou inconnus."""
    if not isinstance(weights, pd.Series) or weights.empty:
        raise ValueError("poids : Series non vide attendue, indexée par titre")
    if weights.index.has_duplicates:
        raise ValueError("poids : titres en double")
    weights = weights.astype(float)
    if not np.isfinite(weights).all():
        raise ValueError("poids : valeur manquante ou infinie")
    unknown = [str(a) for a in weights.index if a not in columns]
    if unknown:
        raise ValueError(f"titres absents des données : {', '.join(unknown)}")
    return weights


@dataclass
class SimulationResult:
    """Trajectoires simulées, richesse de départ 1,0. Pertes en valeurs positives."""

    nav: np.ndarray        # (n_paths, horizon + 1), première colonne = 1,0
    turnover: np.ndarray   # (n_paths, nombre de rebalancements), achat initial compris
    indices: np.ndarray    # (n_paths, horizon) : ligne de l'historique tirée chaque jour
    alpha: float
    recentered: bool
    params: dict

    @property
    def terminal_wealth(self) -> np.ndarray:
        return self.nav[:, -1]

    @property
    def max_drawdown(self) -> np.ndarray:
        """Plus forte baisse depuis un sommet, capital de départ compris (positive)."""
        return (1.0 - self.nav / np.maximum.accumulate(self.nav, axis=1)).max(axis=1)

    def summary(self) -> pd.DataFrame:
        """Valeurs et erreur de simulation (erreur-type due au nombre fini de trajectoires).

        VaR et CVaR : perte à l'horizon, en part du capital, dans la part `alpha` des pires cas.
        L'erreur ne mesure PAS l'incertitude due à un historique court ou à des titres survivants.
        """
        wealth, drawdown, a = self.terminal_wealth, self.max_drawdown, self.alpha
        pnl = pd.Series(wealth - 1.0)
        var, cvar = value_at_risk(pnl, a), conditional_var(pnl, a)
        # Fonction d'influence de la CVaR : l'écart-type des seules pertes extrêmes oublierait
        # que la VaR est elle-même estimée.
        excess = var + np.maximum(-pnl.to_numpy() - var, 0.0) / a
        label = f"{100 * a:g} %"
        rows = {
            "Richesse finale moyenne": (wealth.mean(), _mean_se(wealth)),
            "Richesse finale médiane": (np.median(wealth), _quantile_se(wealth, 0.5)),
            f"Richesse finale, quantile {label}": (np.quantile(wealth, a), _quantile_se(wealth, a)),
            f"VaR {label}": (var, _quantile_se(wealth, a)),
            f"CVaR {label}": (cvar, _mean_se(excess)),
            "Perte maximale médiane": (np.median(drawdown), _quantile_se(drawdown, 0.5)),
            f"Perte maximale, {label} pires cas": (np.quantile(drawdown, 1 - a),
                                                  _quantile_se(drawdown, 1 - a)),
        }
        return pd.DataFrame.from_dict(rows, orient="index",
                                      columns=["valeur", "erreur de simulation"], dtype=float)


def _mean_se(x: np.ndarray) -> float:
    return float(x.std(ddof=1) / np.sqrt(len(x)))


def _quantile_se(x: np.ndarray, q: float) -> float:
    """Erreur-type d'un quantile : intervalle à 95 % des statistiques d'ordre / (2 × 1,96)."""
    n = len(x)
    half = _Z95 * np.sqrt(n * q * (1 - q))
    low = max(int(np.floor(n * q - half)), 0)
    high = min(int(np.ceil(n * q + half)), n - 1)
    ordered = np.sort(x)
    return float((ordered[high] - ordered[low]) / (2 * _Z95))


def simulate_portfolio(returns: pd.DataFrame, weights: pd.Series, *, horizon: int = 252,
                       holding_period: int = 21, block_length: int = BLOCK_LENGTH,
                       n_paths: int = 5000, cost_bps: float = 10.0, alpha: float = 0.05,
                       seed: int = 42, recenter: bool = True) -> SimulationResult:
    """Simule `n_paths` trajectoires de `horizon` périodes d'un portefeuille à poids cibles fixes.

    `returns` : rendements simples par période, dates triées et consécutives (les blocs le
    supposent ; une séance absente n'est pas détectée ici), sans aucune valeur manquante (erreur sinon, avec
    les titres en cause). Retour aux poids cibles toutes les `holding_period` périodes ;
    1 − Σw est de la trésorerie à 0 %. `weights` doit avoir été choisi sans regarder `returns`,
    sinon le résultat est en échantillon, donc flatteur.
    """
    check_panel(returns)
    weights = check_weights(weights, returns.columns)
    if not _is_int(holding_period) or holding_period < 1:
        raise ValueError(f"holding_period doit être un entier ≥ 1, obtenu {holding_period!r}")
    if not 0 <= cost_bps < np.inf:
        raise ValueError(f"cost_bps doit être positif ou nul, obtenu {cost_bps!r}")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha doit être strictement entre 0 et 1, obtenu {alpha!r}")

    # Colonnes dans l'ordre des données : l'ordre des poids ne change pas les arrondis.
    panel = returns[[c for c in returns.columns if c in weights.index]].astype(float)
    weights = weights[panel.columns]
    bad = (~np.isfinite(panel)).sum()
    if bad.any():
        detail = ", ".join(f"{t} ({n})" for t, n in bad[bad > 0].items())
        raise ValueError(f"rendements manquants ou infinis, titre (nombre) : {detail}. Rien n'est "
                         "comblé : raccourcir l'historique ou retirer ces titres explicitement.")
    _refuse_total_loss(panel, "")
    indices = block_indices(len(panel), horizon, n_paths, block_length=block_length, seed=seed)
    if n_paths * min(alpha, 1 - alpha) < _MIN_TAIL:
        raise ValueError(f"trop peu de trajectoires ({n_paths}) pour alpha={alpha:g} : il en faut "
                         f"au moins {_MIN_TAIL} dans la queue")
    if recenter:
        panel = recenter_returns(panel)
        _refuse_total_loss(panel, " après retrait de la moyenne (essayer recenter=False)")

    values, w = panel.to_numpy(), weights.to_numpy()
    cost_rate = cost_bps / 1e4
    nav = np.ones((n_paths, horizon + 1))
    turnover = np.empty((n_paths, -(-horizon // holding_period)))
    for first in range(0, n_paths, _CHUNK):
        rows = slice(first, first + _CHUNK)
        nav[rows, 1:], turnover[rows] = _hold_paths(values, w, indices[rows], holding_period,
                                                    cost_rate)
    return SimulationResult(
        nav=nav, turnover=turnover, indices=indices, alpha=alpha, recentered=recenter,
        params={"horizon": horizon, "holding_period": holding_period, "block_length": block_length,
                "n_paths": n_paths, "cost_bps": cost_bps, "seed": seed, "n_obs": len(panel),
                "n_assets": panel.shape[1]})


def _hold_paths(values: np.ndarray, w: np.ndarray, indices: np.ndarray, holding_period: int,
                cost_rate: float) -> tuple[np.ndarray, np.ndarray]:
    """`walk_forward._hold`, sur plusieurs trajectoires à la fois."""
    n_paths, horizon = indices.shape
    nav, traded = np.empty((n_paths, horizon)), []
    level, held = np.ones(n_paths), np.zeros((n_paths, len(w)))
    for start in range(0, horizon, holding_period):
        window = slice(start, start + holding_period)
        turnover = np.abs(w - held).sum(axis=1)
        turnover[turnover <= _NO_TRADE] = 0.0
        growth = np.cumprod(1.0 + values[indices[:, window]], axis=1)
        value = 1.0 - w.sum() + growth @ w
        if not (value > 0).all():
            raise ValueError("valeur du portefeuille nulle ou négative dans "
                             f"{int((value <= 0).any(axis=1).sum())} trajectoire(s) au moins")
        # Produit des rendements du moteur : `value` entre deux jours, frais retirés du premier.
        factor = value / value[:, :1] * (value[:, :1] - (turnover * cost_rate)[:, None])
        nav[:, window] = level[:, None] * factor
        level = nav[:, window][:, -1]
        held = w * growth[:, -1] / value[:, -1:]
        traded.append(turnover)
    return nav, np.column_stack(traded)


__all__ = ["BLOCK_LENGTH", "SimulationResult", "block_indices", "recenter_returns",
           "simulate_portfolio"]
