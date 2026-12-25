"""Calculs de l'outil web : réglages, refus, et résultats prêts à afficher.

Service entre les pages (`outil/web/`) et le paquet : aucune formule financière ici, seulement des
appels à `portfolio_lab` et la mise en forme. Les résultats rendus sont dérivés (valeur du
portefeuille, poids, statistiques) : jamais de cours, qui ne sont pas redistribuables.
"""
from __future__ import annotations

import datetime as dt
import math
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable

import pandas as pd

import portfolio_lab as pl
from portfolio_lab.backtest import WalkForwardBacktestConfig
from portfolio_lab.config import DEGENERACY_THRESHOLD, RANDOM_SEED
from portfolio_lab.sharpe_test import compare_sharpe

RACINE = Path(__file__).resolve().parents[1]
SNAPSHOT = "yfinance_2026-12-23"
PERIODES = {"daily": 252, "weekly": 52, "monthly": 12}
NOMS_PERIODES = {"daily": "jours de bourse", "weekly": "semaines", "monthly": "mois"}
UNIVERS = ("secteur", "hasard", "tous")
RENDEMENTS: dict[str, Callable] = {
    "moyenne": pl.SampleMean,
    "james-stein": pl.JamesSteinMean,
    "ewma": lambda: pl.EWMAMean(lam=0.94),
}
RISQUES: dict[str, Callable] = {
    "ledoit-wolf": pl.LedoitWolfCovariance,
    "empirique": pl.EmpiricalCovariance,
    "glissante": lambda: pl.RollingCovariance(window=120),
    "ewma": lambda: pl.EWMACovariance(lam=0.94),
}
METHODES = ("1/N", "Variance minimale", "Parité de risque", "Diversification maximale",
            "Moyenne-variance", "Sharpe maximal")


class AucuneDecision(Exception):
    """La fenêtre d'estimation couvre toute la période : rien à mesurer."""


class TropPeuDeTitres(Exception):
    """Les titres cotés au début ne suffisent pas sous le plafond ; le message s'affiche tel quel."""


@dataclass(frozen=True)
class Reglages:
    """Réglages d'un calcul. Les valeurs par défaut sont celles du README (univers A)."""
    debut: str = "2012-01-03"
    fin: str = "2025-12-30"
    titres: int = 80
    univers: str = "secteur"
    frequence: str = "daily"
    fenetre: int = 252
    pas: int = 21
    rendement: str = "moyenne"
    risque: str = "ledoit-wolf"
    rf: float = 0.04
    plafond: float = 0.10
    frais: float = 10.0       # points de base


# --------------------------------------------------------------------------- #
#  Refus et avertissements                                                     #
# --------------------------------------------------------------------------- #
def _nombre(valeur, bas: float, haut: float, entier: bool = False):
    """Nombre fini dans [bas, haut], sinon None. Refuse les booléens et le texte."""
    if isinstance(valeur, bool) or not isinstance(valeur, (int, float)) or not math.isfinite(valeur):
        return None
    if entier and int(valeur) != valeur:
        return None
    return (int(valeur) if entier else float(valeur)) if bas <= valeur <= haut else None


def _date(valeur) -> dt.date | None:
    try:
        return dt.date.fromisoformat(valeur) if isinstance(valeur, str) and len(valeur) == 10 else None
    except ValueError:
        return None


def valider(donnees: dict, limites: tuple[str, str]) -> tuple[Reglages | None, dict[str, str]]:
    """Rend `(réglages, {})`, ou `(None, {champ: raison})`. Rien n'est corrigé en silence."""
    if not isinstance(donnees, dict):
        return None, {"general": "Réglages illisibles."}
    inconnus = set(donnees) - set(asdict(Reglages()))
    if inconnus:
        return None, {"general": f"Réglages inconnus : {', '.join(sorted(map(str, inconnus)))}."}
    brut, erreurs, ok = {**asdict(Reglages()), **donnees}, {}, {}
    debut, fin = _date(brut["debut"]), _date(brut["fin"])
    bas, haut = (dt.date.fromisoformat(d) for d in limites)
    if debut is None or fin is None:
        erreurs["dates"] = "Donner un début et une fin."
    elif fin <= debut:
        erreurs["dates"] = "La fin doit venir après le début."
    elif debut < bas or fin > haut:
        erreurs["dates"] = f"Les cours enregistrés vont du {bas:%d/%m/%Y} au {haut:%d/%m/%Y}."
    for champ, args, texte in (
            ("titres", (10, 120, True), "Choisir entre 10 et 120 actions."),
            ("fenetre", (12, 756, True), "Étudier entre 12 et 756 périodes."),
            ("pas", (1, 60, True), "Décider toutes les 1 à 60 périodes."),
            ("rf", (0.0, 0.08), "Choisir un taux entre 0 et 8 %."),
            ("plafond", (0.02, 1.0), "Choisir un poids maximal entre 2 et 100 %."),
            ("frais", (0.0, 50.0), "Choisir des frais entre 0 et 0,5 %.")):
        ok[champ] = _nombre(brut[champ], *args)
        if ok[champ] is None:
            erreurs[champ] = texte
    for champ, choix in (("univers", UNIVERS), ("frequence", PERIODES), ("rendement", RENDEMENTS),
                         ("risque", RISQUES)):
        if not isinstance(brut[champ], str) or brut[champ] not in choix:
            erreurs[champ] = "Choix inconnu."
    if "titres" not in erreurs and "plafond" not in erreurs and brut["univers"] != "tous" \
            and ok["titres"] * ok["plafond"] <= DEGENERACY_THRESHOLD + 1e-9:
        erreurs["titres"] = (f"{ok['titres']} actions à {100 * ok['plafond']:g} % au plus : tout revient "
                             "presque à 1/N. Ajouter des actions ou relever le poids maximal.")
    if not {"dates", "frequence", "fenetre"} & set(erreurs):
        n = int((fin - debut).days / 365.25 * PERIODES[brut["frequence"]])
        if ok["fenetre"] >= n:
            erreurs["fenetre"] = (f"Il n’y a que {n} {NOMS_PERIODES[brut['frequence']]} : aucune décision "
                                  "possible. Raccourcir le passé étudié.")
    if erreurs:
        return None, erreurs
    return Reglages(debut=brut["debut"], fin=brut["fin"], univers=brut["univers"],
                    frequence=brut["frequence"], rendement=brut["rendement"], risque=brut["risque"],
                    **ok), {}


# --------------------------------------------------------------------------- #
#  Cours                                                                       #
# --------------------------------------------------------------------------- #
def cours_presents(racine: Path = RACINE) -> bool:
    return (racine / "data_cache" / f"{SNAPSHOT}.parquet").is_file()


def manifeste(racine: Path = RACINE):
    return next(m for m in pl.list_snapshots(racine) if m.name == SNAPSHOT)


def charger(racine: Path = RACINE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cours (empreinte vérifiée, sans ceux d'avant la cotation américaine) et constituants."""
    sys.path.insert(0, str(RACINE / "scripts"))
    try:
        from recalcul_readme import ignore_before_listing
    finally:
        sys.path.pop(0)
    cours, _ = ignore_before_listing(pl.load_snapshot(SNAPSHOT, racine))
    nom = manifeste(racine).constituents
    return cours, pl.get_sp500_constituents(snapshot=racine / "data" / "snapshots" / f"{nom}.csv")


def choisir_titres(r: Reglages, constituants: pd.DataFrame, colonnes) -> tuple[list[str], bool]:
    """Titres de l'univers, et vrai s'il a fallu choisir parmi les seuls cours enregistrés."""
    connus = constituants[constituants.index.isin(colonnes)]
    if r.univers == "tous":
        return list(connus.index), True
    selecteur = (pl.StratifiedBySector(r.titres, seed=RANDOM_SEED) if r.univers == "secteur"
                 else pl.RandomN(r.titres, seed=RANDOM_SEED))
    titres = selecteur.select(constituants)
    if set(titres) <= set(colonnes):
        return titres, False
    return selecteur.select(connus), True


# --------------------------------------------------------------------------- #
#  Calcul                                                                      #
# --------------------------------------------------------------------------- #
class _Compteur(pl.CovarianceEstimator):
    """Rend Σ inchangée et signale chaque estimation : une par décision et par méthode."""

    def __init__(self, estimateur, signaler):
        self.estimateur, self.signaler, self.name = estimateur, signaler, estimateur.name

    def estimate(self, returns):
        self.signaler()
        return self.estimateur.estimate(returns)


def arrondi(x, n: int = 4) -> float | None:
    """Nombre JSON : `None` pour un nombre absent ou infini."""
    return None if x is None or not math.isfinite(float(x)) else round(float(x), n)


def fins_de_semaine(serie: pd.Series) -> pd.Series:
    """Dernière valeur de chaque semaine."""
    return serie.groupby(serie.index.to_period("W")).last()


def rotation_moyenne(historique: pd.DataFrame) -> float:
    """Rotation par décision, achat initial exclu."""
    return float(historique.loc[historique["rebalance"] == 1, "turnover"].iloc[1:].mean())


def _variantes(base: pl.ExperimentConfig) -> dict[str, pl.ExperimentConfig]:
    return dict(zip(METHODES, (
        replace(base, optimizer=pl.EqualWeightOptimizer()), base,
        replace(base, optimizer=pl.RiskParityOptimizer()),
        replace(base, optimizer=pl.MaxDiversificationOptimizer()),
        replace(base, objective="max_utility"), replace(base, objective="max_sharpe"))))


def _test(rendements: pd.Series, reference: pd.Series, r: Reglages) -> dict | None:
    """Écart de Sharpe avec 1/N ; `None` si les deux séries ne permettent pas de le mesurer."""
    try:
        c = compare_sharpe(rendements, reference, periods_per_year=PERIODES[r.frequence], rf_annual=r.rf)
    except (ValueError, ZeroDivisionError):
        return None
    if not c["se"] > 0:
        return None
    return {k: arrondi(c[k]) for k in ("gap", "se", "p_value", "mde", "rho")} | {"n": c["n_obs"]}


def calculer(r: Reglages, cours: pd.DataFrame, constituants: pd.DataFrame,
             avancer: Callable[[int, int], None] = lambda fait, total: None) -> dict:
    """Les six méthodes, mêmes données et mêmes réglages. `avancer(fait, total)` suit les décisions."""
    titres, restreint = choisir_titres(r, constituants, cours.columns)
    prix = pl.clean_prices(cours[titres].loc[r.debut:r.fin]).dropna(axis=1, how="all")
    prix = pl.resample_prices(prix, r.frequence).dropna(how="all")
    fenetres = len(range(r.fenetre, len(prix) - 1, r.pas))
    if not fenetres:
        raise AucuneDecision
    cotes = int(prix.iloc[:r.fenetre + 1].notna().all().sum())
    if cotes * r.plafond <= DEGENERACY_THRESHOLD + 1e-9:
        raise TropPeuDeTitres(f"Seulement {cotes} actions ont assez de cours au début de la période : avec "
                              f"{100 * r.plafond:g} % au plus par action, tout revient presque à 1/N.")
    fait, total = 0, fenetres * len(METHODES)

    def signaler():
        nonlocal fait
        fait += 1
        avancer(min(fait, total), total)

    base = pl.ExperimentConfig(
        universe=pl.AllUniverse(), frequency=r.frequence, return_mode="simple",
        cov_estimator=_Compteur(RISQUES[r.risque](), signaler), mean_estimator=RENDEMENTS[r.rendement](),
        objective="min_variance", optimizer=pl.CVXPYOptimizer(), long_only=True, w_max=r.plafond,
        risk_free_annual=r.rf)
    res = pl.run_oos_benchmark(prix, _variantes(base), backtest_config=WalkForwardBacktestConfig(
        estimation_window=r.fenetre, holding_period=r.pas, transaction_cost_bps=r.frais, long_only=True,
        frequency=r.frequence, risk_free_annual=r.rf))
    return _mettre_en_forme(res, r, constituants, restreint)


def _mettre_en_forme(res: dict, r: Reglages, constituants: pd.DataFrame, restreint: bool) -> dict:
    ref = res[METHODES[0]]
    nav0, detenus = ref.history["strategy_nav"], ref.weights_history.notna().sum(axis=1)
    if ref.weights_history.empty:
        raise AucuneDecision
    secteur = constituants["sector"].reindex(ref.weights_history.columns).fillna("Autre")
    noms = sorted(secteur.unique())
    out = {"meta": {
        "reglages": asdict(r), "titres_debut": int(detenus.iloc[0]), "titres_fin": int(detenus.iloc[-1]),
        "restreint": restreint, "methodes": METHODES, "secteurs": noms,
        "debut": str(nav0.index[0].date()), "fin": str(nav0.index[-1].date()),
        "dates": [str(d.date()) for d in fins_de_semaine(pd.Series(nav0.index, index=nav0.index))],
        "decisions": [str(d.date()) for d in ref.weights_history.index]}, "runs": {}, "poids": {}}
    for i, x in enumerate(res.values()):
        h, m = x.history, x.metrics
        nav = h["strategy_nav"]
        baisse = nav / nav.cummax().clip(lower=1) - 1
        out["runs"][f"{i}|{r.plafond:g}|{r.frais:g}"] = {
            "nav": [arrondi(v) for v in fins_de_semaine(nav)],
            "dd": [arrondi(v) for v in baisse.groupby(baisse.index.to_period("W")).min()],
            "cagr": arrondi(m["CAGR (%)"], 2), "vol": arrondi(m["Vol annualized (%)"], 2),
            "sharpe": arrondi(m["Sharpe"], 3), "mdd": arrondi(m["Max drawdown (%)"], 2),
            "rot": arrondi(rotation_moyenne(h)), "replis": int(m["Fallback count"]),
            "test": _test(h["strategy_return"], ref.history["strategy_return"], r) if i else None}
        w = x.weights_history.fillna(0.0)
        parts = w.T.groupby(secteur).sum().T.reindex(columns=noms)
        out["poids"][f"{i}|{r.plafond:g}"] = {
            "sect": [[arrondi(v, 3) for v in parts[n]] for n in noms],
            "top": [[[t, arrondi(v, 3)] for t, v in ligne.nlargest(8).items() if v > 5e-4]
                    for _, ligne in w.iterrows()],
            "n": [int((ligne > 5e-4).sum()) for _, ligne in w.iterrows()],
            "plaf": [int((ligne > r.plafond - 1e-4).sum()) for _, ligne in w.iterrows()]}
    return out
