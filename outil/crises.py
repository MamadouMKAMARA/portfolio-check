"""Page « Crises » : simulation par blocs, crises rejouées et chocs (B-045).

Assemble les fonctions de `portfolio_lab` sur les cours enregistrés, jamais le réseau. Les tables rendues par `stress_inputs` sont
gardées en mémoire et partagées : ne pas les modifier.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

import portfolio_lab as pl
from outil.calculs import RACINE, SNAPSHOT
from outil.conclure import TITRES_EXCLUS

STRESS_SNAPSHOT = SNAPSHOT
STRESS_ESTIMATION = 504           # séances réservées au choix des poids, avant tout le reste
STRESS_W_MAX = 0.10
STRESS_EXCLUDED = TITRES_EXCLUS   # cours recopiés avant leur cotation américaine (B-049)
STRESS_PORTFOLIOS = ("1/N", "CVaR minimale")
STRESS_LIMITS = (
    "Description du passé, ni prévision ni conseil. Aucun chiffre ne dit quel portefeuille choisir.",
    "La simulation ne mélange que des jours déjà vus : une crise absente de l'historique (2008, "
    "par exemple) n'y apparaît pas.",
    "L'erreur de simulation ne mesure que le nombre fini de trajectoires, pas l'incertitude, bien "
    "plus grande, due à un historique court.",
    "Titres du S&P 500 d'aujourd'hui, cotés sans interruption depuis 2012 : les faillites "
    "manquent, donc les pertes passées sont sous-estimées.",
    "Dates de crise choisies après coup. Chocs calculés avec une loi normale, qui sous-estime "
    "les pertes extrêmes, et sans dire s'ils sont probables.",
)


@dataclass
class StressInputs:
    prices: pd.DataFrame      # prix bruts des titres cotés sans trou
    returns: pd.DataFrame     # rendements postérieurs à l'estimation des poids
    weights: dict             # nom -> poids, estimés avant `returns`
    excluded: list            # titres écartés, à afficher


@lru_cache(maxsize=4)
def stress_inputs(root: str | None = None) -> StressInputs:
    """Données et poids de la page « Crises ».

    `root` : dépôt contenant `data_cache/` (celui-ci par défaut). Lève `FileNotFoundError` si le
    snapshot est absent. Les poids n'utilisent que les premières séances, exclues de la suite.
    """
    raw = pl.load_snapshot(STRESS_SNAPSHOT, root or RACINE)
    keep = [t for t in raw.columns if raw[t].notna().all() and t not in STRESS_EXCLUDED]
    prices = raw[keep]
    returns = pl.period_returns(prices, prices.index[0], prices.index[-1])
    before, after = returns.iloc[:STRESS_ESTIMATION], returns.iloc[STRESS_ESTIMATION:]
    zeros = np.zeros(len(keep))
    cvar = pl.CVaROptimizer(before, 0.95).solve(zeros, before.cov(), w_max=STRESS_W_MAX)
    weights = {"1/N": pd.Series(1 / len(keep), index=keep),
               "CVaR minimale": pd.Series(cvar, index=keep)}
    return StressInputs(prices, after, weights, [t for t in raw.columns if t not in keep])


def stress_simulation(portfolio: str, horizon: int, block_length: int, recenter: bool,
                      root: str | None = None, n_paths: int = 5000) -> dict:
    """Tableau (valeur et erreur de simulation, en %) et pertes à l'horizon, en %."""
    inputs = stress_inputs(root)
    res = pl.simulate_portfolio(inputs.returns, inputs.weights[portfolio], horizon=horizon,
                                block_length=block_length, recenter=recenter, n_paths=n_paths)
    return {"summary": 100 * res.summary(), "losses": 100 * (1 - res.terminal_wealth)}


def stress_replays(portfolio: str, root: str | None = None) -> pd.DataFrame:
    inputs = stress_inputs(root)
    return pl.replay_crises(inputs.prices, inputs.weights[portfolio])


def stress_shock(portfolio: str, vol_multiplier: float, corr_to_one: float,
                 root: str | None = None) -> pd.DataFrame:
    """Risque à 21 séances, avant et après le choc."""
    inputs = stress_inputs(root)
    return pl.shock_table(inputs.returns.cov(), inputs.weights[portfolio],
                          {"Sans choc": (1.0, 0.0), "Avec choc": (vol_multiplier, corr_to_one)},
                          horizon=21)
