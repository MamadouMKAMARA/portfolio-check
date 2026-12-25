"""Tests de crise : rejeu de périodes passées et chocs hypothétiques (B-045).

- **Rejeu** (`replay`, `replay_crises`) : les poids donnés, détenus pendant une période passée
  par le moteur `walk_forward.run_windows` (dérive et frais compris).
- **Choc** (`stress_covariance`, `shock_table`) : volatilités multipliées et corrélations
  poussées vers 1.

Aucune donnée n'est comblée : un titre sans prix ou troué pendant la période est une erreur qui le
nomme, sauf demande explicite de l'exclure. Donner des prix BRUTS : après `clean_prices`, les
trous sont déjà remplis et ne se voient plus. Aucun de ces chiffres n'est une prévision.
Fiche : `docs/tickets/B-045-simulation-stress.md`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from .simulation import check_panel, check_weights
from .walk_forward import run_windows

# (clôture de départ, dernière clôture). Dates reprises des événements de
# `benchmark_demo/core/presets.py`, choisies APRÈS COUP : elles isolent la baisse. 2008 part de la
# clôture précédant la faillite de Lehman (lundi 2008-09-15), pas du sommet de 2007.
HISTORICAL_CRISES = {
    "Crise financière 2008": ("2008-09-12", "2009-03-09"),
    "COVID-19 2020": ("2020-02-19", "2020-03-23"),
    "Resserrement 2022": ("2022-01-03", "2022-10-12"),
}

# Nom -> (multiplicateur de volatilité, part du chemin vers une corrélation de 1).
HYPOTHETICAL_SHOCKS = {
    "Référence": (1.0, 0.0),
    "Volatilités × 2": (2.0, 0.0),
    "Corrélations à mi-chemin de 1": (1.0, 0.5),
    "Corrélations à 1": (1.0, 1.0),
    "Volatilités × 2 et corrélations à mi-chemin de 1": (2.0, 0.5),
}


# Écart maximal, en jours, entre deux clôtures : au-delà, des séances manquent. Le plus long arrêt
# récent de la Bourse américaine (11 septembre 2001) sépare deux clôtures de 7 jours.
MAX_GAP_DAYS = 10


class PeriodNotCoveredError(ValueError):
    """La période demandée déborde des dates disponibles."""


class MissingPricesError(ValueError):
    """Des titres n'ont pas toutes leurs données pendant la période."""

    def __init__(self, message: str, unquoted: list[str], holes: dict[str, int]):
        super().__init__(message)
        self.unquoted, self.holes = unquoted, holes


# --------------------------------------------------------------------------- #
#  Rejeu historique                                                            #
# --------------------------------------------------------------------------- #
def _period(data: pd.DataFrame, start, end, kind: str,
            max_gap_days: int) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Lignes utiles de la période et date de la clôture de départ. Ne regarde pas les cases vides,
    mais refuse des séances absentes : leurs pertes disparaîtraient ou se fondraient en un jour."""
    if kind not in ("prices", "returns"):
        raise ValueError(f"kind inconnu : {kind!r} (attendu 'prices' ou 'returns')")
    index = data.index
    check_panel(data)
    if (not isinstance(index, pd.DatetimeIndex) or index.tz is not None
            or not index.equals(index.normalize())):
        raise ValueError("données : dates sans heure ni fuseau horaire attendues")
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start >= end:
        raise ValueError(f"période vide ou inversée : {start.date()} → {end.date()}")
    if start < index[0] or end > index[-1]:
        raise PeriodNotCoveredError(
            f"période {start.date()} → {end.date()} hors des données, qui vont du "
            f"{index[0].date()} au {index[-1].date()}")
    first = index.searchsorted(start, side="right") - 1  # dernière clôture ≤ start
    last = index.searchsorted(end, side="right")
    if last - first < 2:
        raise ValueError(f"aucune séance dans la période {start.date()} → {end.date()}")
    used = index[first:last]
    marks = used.append(pd.DatetimeIndex([end])) if end > used[-1] else used
    gaps = marks[1:] - marks[:-1]
    if gaps.max() > pd.Timedelta(days=max_gap_days):
        k = int(gaps.argmax())
        raise MissingPricesError(
            f"séances absentes : aucune donnée entre le {marks[k].date()} et le "
            f"{marks[k + 1].date()} (plus de {max_gap_days} jours)", [], {})
    return data.iloc[first + (kind == "returns"):last], index[first]


def _missing(rows: pd.DataFrame, kind: str) -> tuple[list[str], dict[str, int]]:
    """(titres sans aucune donnée, {titre troué: nombre de séances sans donnée}).

    Un prix nul, négatif ou infini, ou un rendement sous −100 %, compte comme absent."""
    values = rows.astype(float)
    count = (~(np.isfinite(values) & (values > 0 if kind == "prices" else values >= -1))).sum()
    unquoted = [c for c in rows.columns if count[c] == len(rows)]
    return unquoted, {c: int(count[c]) for c in rows.columns if 0 < count[c] < len(rows)}


def _refuse_missing(rows: pd.DataFrame, kind: str) -> None:
    unquoted, holes = _missing(rows, kind)
    parts = []
    if unquoted:
        parts.append(f"titres sans aucun prix sur la période : {', '.join(map(str, unquoted))}")
    if holes:
        parts.append("titres troués (séances sans prix) : "
                     + ", ".join(f"{t} ({n})" for t, n in holes.items()))
    if parts:
        raise MissingPricesError(" ; ".join(parts), unquoted, holes)


def _to_returns(rows: pd.DataFrame, kind: str) -> pd.DataFrame:
    if kind == "returns":
        return rows.astype(float)
    return rows.pct_change(fill_method=None).iloc[1:]


def period_returns(data: pd.DataFrame, start, end, *, kind: str = "prices",
                   max_gap_days: int = MAX_GAP_DAYS) -> pd.DataFrame:
    """Rendements de la clôture de `start` (ou la précédente) à celle de `end`, sans aucun trou.

    `kind="returns"` : `data` contient déjà des rendements simples. Lève `PeriodNotCoveredError`
    si la période déborde des données, `MissingPricesError` si un titre ou des séances y manquent.
    """
    rows, _ = _period(data, start, end, kind, max_gap_days)
    _refuse_missing(rows, kind)
    return _to_returns(rows, kind)


@dataclass
class ReplayResult:
    """Rejeu d'une période. Pertes en valeurs positives, rendements signés."""

    nav: pd.Series            # 1,0 à la clôture de départ
    turnover: float           # rotation cumulée, achat initial compris
    excluded: list[str]       # titres écartés faute de données (missing="drop")
    excluded_weight: float    # Σ|w| de ces titres, réparti au prorata sur les autres

    @property
    def total_return(self) -> float:
        return float(self.nav.iloc[-1] - 1.0)

    @property
    def max_drawdown(self) -> float:
        return float((1.0 - self.nav / self.nav.cummax()).max())

    @property
    def worst_day(self) -> float:
        return float(self.nav.pct_change(fill_method=None).min())


def replay(data: pd.DataFrame, weights: pd.Series, start, end, *, kind: str = "prices",
           holding_period: int = 21, cost_bps: float = 10.0,
           missing: str = "raise", max_gap_days: int = MAX_GAP_DAYS) -> ReplayResult:
    """Détient `weights` pendant une période passée, avec le moteur walk-forward.

    `missing="drop"` écarte les titres sans prix ou troués et répartit leur poids au prorata des
    autres ; ils sont listés dans le résultat. Écarter ces titres regarde toute la période : c'est
    un rejeu d'exposition, pas un backtest. Refusé avec des ventes à découvert : le prorata
    changerait le levier, voire le sens du portefeuille. Un titre de poids nul est ignoré.
    """
    if missing not in ("raise", "drop"):
        raise ValueError(f"missing inconnu : {missing!r} (attendu 'raise' ou 'drop')")
    if holding_period < 1 or not 0 <= cost_bps < np.inf:
        raise ValueError("holding_period ≥ 1 et cost_bps ≥ 0 attendus")
    weights = check_weights(weights, data.columns)
    weights = weights[weights != 0]
    if weights.empty:
        raise ValueError("poids : tous nuls")
    check_panel(data)
    rows, first_close = _period(data[list(weights.index)], start, end, kind, max_gap_days)

    unquoted, holes = _missing(rows, kind)
    excluded = [*unquoted, *holes] if missing == "drop" else []
    kept = weights.drop(excluded)
    if excluded and (weights < 0).any():
        raise ValueError(f"missing='drop' impossible avec des ventes à découvert (à exclure : "
                         f"{', '.join(map(str, excluded))})")
    if excluded and len(kept):
        rows, kept = rows[kept.index], kept * (weights.sum() / kept.sum())
    else:
        _refuse_missing(rows, kind)
    returns = _to_returns(rows, kind)

    windows = ((returns.index[i], returns.iloc[:0], returns.iloc[i:i + holding_period])
               for i in range(0, len(returns), holding_period))
    history, _ = run_windows(windows, lambda train, prev: (kept, 0), cost_rate=cost_bps / 1e4)
    nav = pd.concat([pd.Series([1.0], index=[first_close]), history["strategy_nav"]])
    return ReplayResult(nav=nav, turnover=float(history["turnover"].sum()),
                        excluded=[str(t) for t in excluded],
                        excluded_weight=float(weights[excluded].abs().sum()))


def replay_crises(data: pd.DataFrame, weights: pd.Series, crises: dict | None = None,
                  **kwargs) -> pd.DataFrame:
    """Une ligne par crise, y compris celles qui ne peuvent pas être rejouées (« Statut »).

    `kwargs` : options de `replay`. Seuls l'absence de période ou de prix devient un statut ;
    toute autre erreur remonte.
    """
    rows = {}
    for name, (start, end) in (HISTORICAL_CRISES if crises is None else crises).items():
        row = {"Statut": "rejouée", "Début": start, "Fin": end, "Séances": np.nan,
               "Rendement (%)": np.nan, "Perte maximale (%)": np.nan, "Pire jour (%)": np.nan,
               "Titres exclus": "", "Poids exclu (%)": np.nan}
        try:
            out = replay(data, weights, start, end, **kwargs)
        except (PeriodNotCoveredError, MissingPricesError) as exc:
            row["Statut"] = f"non rejouée : {exc}"
        else:
            row.update({"Début": str(out.nav.index[0].date()),  # clôtures réellement utilisées
                        "Fin": str(out.nav.index[-1].date()), "Séances": len(out.nav) - 1, "Rendement (%)": 100 * out.total_return,
                        "Perte maximale (%)": 100 * out.max_drawdown,
                        "Pire jour (%)": 100 * out.worst_day,
                        "Titres exclus": ", ".join(out.excluded),
                        "Poids exclu (%)": 100 * out.excluded_weight})
        rows[name] = row
    return pd.DataFrame.from_dict(rows, orient="index")


# --------------------------------------------------------------------------- #
#  Chocs hypothétiques                                                         #
# --------------------------------------------------------------------------- #
def stress_covariance(cov, *, vol_multiplier=1.0, corr_to_one: float = 0.0):
    """Covariance choquée : volatilités × `vol_multiplier`, corrélations C' = (1−λ)·C + λ·11ᵀ.

    `corr_to_one` = λ entre 0 (inchangé) et 1 (toutes les corrélations à 1). C' reste une matrice
    de corrélation : mélange à poids positifs de deux matrices semi-définies positives de
    diagonale 1. Une corrélation négative remonte aussi vers 1. `vol_multiplier` : un nombre, ou
    une Series par titre. Rend le même type que `cov`.
    """
    values = np.asarray(cov, dtype=float)
    if values.ndim != 2 or values.shape[0] != values.shape[1] or not np.isfinite(values).all():
        raise ValueError("covariance : matrice carrée sans valeur manquante attendue")
    if not 0 <= corr_to_one <= 1:
        raise ValueError(f"corr_to_one doit être entre 0 et 1, obtenu {corr_to_one!r}")
    if isinstance(vol_multiplier, pd.Series):
        if not isinstance(cov, pd.DataFrame) or set(vol_multiplier.index) != set(cov.columns):
            raise ValueError("vol_multiplier par titre : mêmes titres que la covariance attendus")
        vol_multiplier = vol_multiplier.reindex(cov.columns)
    k = np.broadcast_to(np.asarray(vol_multiplier, dtype=float), values.shape[:1])
    if not (np.isfinite(k) & (k > 0)).all():
        raise ValueError("vol_multiplier doit être strictement positif")
    variances = np.diag(values)
    if not (variances > 0).all():
        raise ValueError("covariance : variance nulle ou négative, corrélation indéfinie")
    vol = np.sqrt(variances)
    corr = values / np.outer(vol, vol)
    if not np.allclose(corr, corr.T, atol=1e-10):
        raise ValueError("covariance non symétrique")
    if np.linalg.eigvalsh(corr).min() < -1e-8 * len(corr):
        raise ValueError("covariance non semi-définie positive")
    corr = (1.0 - corr_to_one) * (corr + corr.T) / 2 + corr_to_one
    np.fill_diagonal(corr, 1.0)
    out = corr * np.outer(vol * k, vol * k)
    return pd.DataFrame(out, cov.index, cov.columns) if isinstance(cov, pd.DataFrame) else out


def shock_table(cov: pd.DataFrame, weights: pd.Series, shocks: dict | None = None, *,
                horizon: int = 1, alpha: float = 0.05) -> pd.DataFrame:
    """Volatilité, VaR et CVaR du portefeuille à `horizon` périodes, sous chaque choc.

    `cov` par période. Loi normale de moyenne nulle, périodes indépendantes (×√horizon) : le plus
    simple, et trop optimiste sur les pertes extrêmes. Le multiple compare à la matrice non
    choquée. Avec des ventes à découvert, des corrélations plus fortes peuvent RÉDUIRE le risque.
    """
    if not 0 < alpha < 1 or horizon < 1:
        raise ValueError("alpha entre 0 et 1 et horizon ≥ 1 attendus")
    if cov.columns.has_duplicates:
        raise ValueError("covariance : titres en double")
    weights = check_weights(weights, cov.columns)
    cov = cov.loc[weights.index, weights.index]

    def volatility(matrix: pd.DataFrame) -> float:
        w = weights.to_numpy()
        return float(np.sqrt(max(w @ matrix.to_numpy() @ w, 0.0) * horizon))

    base, z = volatility(stress_covariance(cov)), norm.ppf(1 - alpha)
    rows = {}
    for name, (k, lam) in (HYPOTHETICAL_SHOCKS if shocks is None else shocks).items():
        vol = volatility(stress_covariance(cov, vol_multiplier=k, corr_to_one=lam))
        rows[name] = {"Volatilité (%)": 100 * vol, "VaR (%)": 100 * z * vol,
                      "CVaR (%)": 100 * vol * norm.pdf(z) / alpha,
                      "Multiple de la référence": vol / base if base > 0 else np.nan}
    return pd.DataFrame.from_dict(rows, orient="index")


__all__ = ["HISTORICAL_CRISES", "HYPOTHETICAL_SHOCKS", "MissingPricesError",
           "PeriodNotCoveredError", "ReplayResult", "period_returns", "replay", "replay_crises",
           "shock_table", "stress_covariance"]
