"""Étude Σ : l'estimateur de la covariance change-t-il la volatilité réalisée de la variance minimale ?

Le protocole ``docs/etudes/sigma_french_protocole.md`` fait foi (les « § » y renvoient).

    python scripts/etude_sigma_french.py importer --zip49 A --zip30 B --date AAAA-MM-JJ [--racine R]
    python scripts/etude_sigma_french.py calculer --date AAAA-MM-JJ [--racine R] [--jobs n]
        [--sortie dossier] [--comparer resultats.json]
    python scripts/etude_sigma_french.py calculer --zip49 A --zip30 B --autre-version

Les données de French ne sont pas redistribuables : les prix restent dans ``data_cache/`` (hors
git) et les sorties ne contiennent que des chiffres agrégés.
"""
from __future__ import annotations

import os
import sys

if __name__ == "__main__":
    # Un seul fil BLAS : mêmes derniers chiffres d'un lancement à l'autre ; hérité par les
    # processus fils. À fixer avant l'import de numpy.
    for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                      "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(_variable, "1")

import argparse
import hashlib
import json
import math
import re
import time
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for _dossier in (REPO / "scripts", REPO):  # le paquet et les scripts de CE dépôt
    if str(_dossier) not in sys.path:
        sys.path.insert(0, str(_dossier))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from recalcul_readme import COVARIANCES  # noqa: E402  (réglages du README, sans ajustement)

from portfolio_lab.data_store import load_snapshot, prices_sha256, save_snapshot  # noqa: E402
from portfolio_lab.estimators import EmpiricalCovariance  # noqa: E402
from portfolio_lab.optimizers import AnalyticLagrangian, CVXPYOptimizer  # noqa: E402
from portfolio_lab.walk_forward import iter_windows  # noqa: E402

REFERENCE = "Empirique"
ESTIMATEURS = {REFERENCE: EmpiricalCovariance(), **COVARIANCES}
COMPARES = list(COVARIANCES)
ANNEE = 252
BLOCS = (6, 1, 12)  # le premier est le bloc principal (§6)
SEUIL = 0.5         # points de volatilité annuelle (§7)
COUT_PB = 10.0
TOL_POIDS = 1e-6
TOL_EXCES = 1e-3
ROLES = {"P": "principal", "S1": "secondaire", "S2": "secondaire",
         "D_avant": "descriptif", "D_depuis": "descriptif"}
NON_CONCLUANT = "on ne peut pas conclure"
SENS = "sens établi, importance non établie"
AVIS_VERSION = ("AUTRE VERSION des fichiers de French, sans snapshot : les chiffres peuvent "
                "différer de ceux de l'étude.")


@dataclass(frozen=True)
class Reglages:
    """Constantes du protocole, réunies pour que les tests travaillent sur de petits panneaux."""

    fin: str = "2026-10-31"
    derniere_seance: str = "2026-10-30"
    debut_max: str = "1975-12-31"  # « après 1975 » : début de P postérieur à cette date
    coupure_d: str = "2013-01-01"
    n49: int = 49
    n30: int = 30
    estimation: int = 252
    detention: int = 21
    tirages: int = 10_000
    graine: int = 42
    duree_max: float = 1800.0


# --------------------------------------------------------------------------- #
#  Lecture des fichiers de French                                             #
# --------------------------------------------------------------------------- #
_ETIQUETTE = re.compile(r"\s*average\s+value\s+weighted\s+returns\s*--\s*daily\s*,*\s*", re.I)
_LIGNE = re.compile(r"\s*\d{8}\s*,")


def lire_table(texte: str, n_colonnes: int) -> pd.DataFrame:
    """Table « Average Value Weighted Returns -- Daily » en rendements décimaux (§2).

    La table est choisie par son étiquette, jamais par sa position : le même fichier contient la
    table équipondérée, de forme identique. Les codes −99,99 et −999 deviennent manquants AVANT
    la division par 100 (sinon ils passeraient pour des pertes de −100 %).
    """
    lignes = texte.splitlines()
    places = [i for i, ligne in enumerate(lignes) if _ETIQUETTE.fullmatch(ligne)]
    if len(places) != 1:
        raise ValueError(f"étiquette « Average Value Weighted Returns -- Daily » présente "
                         f"{len(places)} fois (attendu : 1)")
    i = places[0] + 1
    while i < len(lignes) and not lignes[i].strip():
        i += 1
    if i >= len(lignes) or not lignes[i].lstrip().startswith(","):
        raise ValueError("ligne d'en-tête introuvable après l'étiquette")
    noms = [nom.strip() for nom in lignes[i].split(",")[1:]]
    if len(noms) != n_colonnes or len(set(noms)) != len(noms) or not all(noms):
        raise ValueError(f"{len(noms)} colonnes (attendu : {n_colonnes}, noms distincts)")

    dates, valeurs = [], []
    i += 1
    while i < len(lignes) and _LIGNE.match(lignes[i]):
        champs = lignes[i].split(",")
        if len(champs) != n_colonnes + 1:
            raise ValueError(f"ligne {i + 1} : {len(champs) - 1} valeurs, attendu {n_colonnes}")
        dates.append(champs[0].strip())
        valeurs.append([float(champ) for champ in champs[1:]])
        i += 1
    suite = next((ligne for ligne in lignes[i:] if ligne.strip()), "")
    if _LIGNE.match(suite):  # une ligne vide au milieu tronquerait la table sans bruit
        raise ValueError(f"table interrompue à la ligne {i + 1}")
    if not dates:
        raise ValueError("table vide")
    index = pd.DatetimeIndex(pd.to_datetime(dates, format="%Y%m%d"), name="date")
    if index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError("dates en doublon ou non triées")
    tableau = np.array(valeurs, dtype=float)
    tableau[tableau <= -99.98] = np.nan
    return pd.DataFrame(tableau / 100.0, index=index, columns=noms)


def lire_zip(chemin: str | Path, n_colonnes: int) -> tuple[pd.DataFrame, str]:
    """(table, SHA-256 du zip). Le zip doit contenir un seul CSV."""
    octets = Path(chemin).read_bytes()
    with zipfile.ZipFile(chemin) as archive:
        membres = [m for m in archive.namelist() if m.lower().endswith(".csv")]
        if len(membres) != 1:
            raise ValueError(f"{Path(chemin).name} : {len(membres)} fichiers CSV (attendu : 1)")
        texte = archive.read(membres[0]).decode("latin-1")
    return lire_table(texte, n_colonnes), hashlib.sha256(octets).hexdigest()


def panneau_complet(rendements: pd.DataFrame, nom: str, *,
                    apres_les_trous: bool = False) -> pd.DataFrame:
    """Lignes sans trou jusqu'à la dernière date (§2).

    Par défaut (S2) : depuis la première date complète, et tout trou ultérieur arrête le calcul.
    Avec ``apres_les_trous`` (P, §10) : depuis la date qui suit la dernière date incomplète ; une
    dernière ligne incomplète arrête le calcul.
    """
    complet = rendements.notna().all(axis=1).to_numpy()
    if not complet.any():
        raise ValueError(f"{nom} : aucune date où toutes les séries sont présentes")
    debut = int(complet.argmax())
    if apres_les_trous and not complet.all():
        debut = int(np.flatnonzero(~complet)[-1]) + 1
        if debut == len(complet):
            ligne = rendements.iloc[-1]
            raise ValueError(f"{nom} : dernière date incomplète, le {rendements.index[-1].date()} : "
                             f"{', '.join(ligne.index[ligne.isna()])}")
    panneau = rendements.iloc[debut:]
    trous = panneau.isna()
    if trous.to_numpy().any():
        date = trous.any(axis=1).idxmax()
        series = ", ".join(trous.columns[trous.loc[date]])
        raise ValueError(f"{nom} : valeur manquante après le début "
                         f"({panneau.index[0].date()}), le {date.date()} : {series}")
    return panneau


def panneaux(r49: pd.DataFrame, r30: pd.DataFrame, regl: Reglages):
    """(panneau de P et S1, panneau de S2) selon les §2 et §3."""
    fin = pd.Timestamp(regl.fin)
    p = panneau_complet(r49.loc[r49.index <= fin], "P", apres_les_trous=True)
    debut = p.index[0]
    if debut > pd.Timestamp(regl.debut_max):
        raise ValueError(f"P : début le {debut.date()}, après la limite {regl.debut_max}")
    avant = r30.loc[r30.index < debut]
    if avant.empty:
        raise ValueError("S2 : aucune donnée avant le début de P")
    s2 = panneau_complet(avant, "S2")
    for nom, x in (("P", p), ("S2", s2)):
        if len(x) < regl.estimation + 2 * regl.detention:
            raise ValueError(f"{nom} : {len(x)} séances, trop peu pour deux périodes")
    return p, s2


# --------------------------------------------------------------------------- #
#  Poids et détention                                                         #
# --------------------------------------------------------------------------- #
def resoudre(sigma: np.ndarray, long_only: bool):
    """Poids de variance minimale contrôlés (§8) : (poids, excès de variance, borne atteinte).

    Aucun repli : un échec du solveur, même signalé par un simple avertissement « inaccurate »,
    lève une erreur. L'excès vaut NaN en S1 quand la forme fermée sort des bornes (le protocole
    ne définit alors aucun contrôle d'optimalité).
    """
    with warnings.catch_warnings(record=True) as recus:
        warnings.simplefilter("always")
        w = CVXPYOptimizer().solve(np.zeros(len(sigma)), sigma, objective="min_variance",
                                   long_only=long_only, w_max=1.0)
    if any("inaccurate" in str(a.message).lower() for a in recus):
        raise RuntimeError("solveur : solution « inaccurate »")
    if w is None:
        raise RuntimeError("solveur : aucune solution")
    w = np.asarray(w, dtype=float)
    if not np.isfinite(w).all() or abs(w.sum() - 1.0) > TOL_POIDS:
        raise RuntimeError(f"poids invalides (somme = {w.sum()!r})")
    if long_only:
        if w.min() < -TOL_POIDS:
            raise RuntimeError(f"poids négatif : {w.min():.3g}")
        w = np.where(w < 0.0, 0.0, w)
    elif np.abs(w).max() > 1.0 + TOL_POIDS:
        raise RuntimeError(f"poids hors bornes : {np.abs(w).max():.8f}")
    w = w / w.sum()
    variance = float(w @ sigma @ w)
    borne = bool(not long_only and np.abs(w).max() >= 1.0 - TOL_POIDS)
    if long_only:
        exces = 2.0 * (variance - float((sigma @ w).min())) / variance
    else:
        exact = AnalyticLagrangian().solve(np.zeros(len(sigma)), sigma, objective="min_variance")
        if np.abs(exact).max() <= 1.0:
            exces = variance / float(exact @ sigma @ exact) - 1.0
        else:
            exces = float("nan")
    if not variance > 0 or exces > TOL_EXCES:
        raise RuntimeError(f"optimalité non atteinte (excès de variance {exces:.3g})")
    return w, exces, borne


def detenir(test: np.ndarray, poids: np.ndarray):
    """Détention avec dérive (§5) : (rendements quotidiens, poids dérivés en fin de période).

    La valeur est Σ w_i·Π(1+r_i), 1 au départ puisque les poids somment à 1 ; la formule vaut
    aussi avec des poids négatifs.
    """
    croissance = np.cumprod(1.0 + test, axis=0)
    valeur = croissance @ poids
    if not (valeur > 0).all():
        raise RuntimeError("valeur du portefeuille nulle ou négative pendant la détention")
    avant = np.concatenate(([poids.sum()], valeur[:-1]))
    return valeur / avant - 1.0, poids * croissance[-1] / valeur[-1]


def calculer_serie(rendements: pd.DataFrame, essai: str, nom: str, long_only: bool,
                   regl: Reglages, echeance: float = math.inf, fenetres=iter_windows) -> dict:
    """Toutes les périodes d'un (essai, estimateur). ``nom="1/N"`` donne le repère.

    ``fenetres`` n'est remplaçable que pour le test anti-fuite, qui injecte une fuite exprès.
    """
    if rendements.isna().to_numpy().any():  # iter_windows retirerait la colonne sans le dire
        raise ValueError(f"{essai} : valeurs manquantes dans le panneau")
    n = rendements.shape[1]
    sortie = {cle: [] for cle in ("dates", "poids", "rend", "rend_moteur", "rot", "rot_moteur",
                                  "exces", "borne", "conditionnement")}
    derive = precedent = None
    for date, train, test in fenetres(rendements, regl.estimation, regl.detention,
                                      min_test_len=regl.detention):
        if time.time() > echeance:
            raise RuntimeError(f"arrêt : calcul au-delà de {regl.duree_max / 60:.0f} minutes")
        if train.shape[1] != n:
            raise RuntimeError(f"{essai} : univers incomplet le {date.date()}")
        if nom == "1/N":
            w, exces, borne, cond = np.full(n, 1.0 / n), float("nan"), False, float("nan")
        else:
            try:
                sigma = np.asarray(ESTIMATEURS[nom].estimate(train), dtype=float) * ANNEE
                w, exces, borne = resoudre(sigma, long_only)
                cond = float(np.linalg.cond(sigma))
            except Exception as exc:
                raise RuntimeError(f"essai {essai}, estimateur {nom}, {date.date()} : "
                                   f"{exc}") from exc
        valeurs = test.to_numpy(dtype=float)
        quotidiens, suivant = detenir(valeurs, w)
        sortie["dates"].append(date)
        sortie["poids"].append(w)
        sortie["rend"].append(quotidiens)
        sortie["rend_moteur"].append(valeurs @ w)
        sortie["rot"].append(np.nan if derive is None else np.abs(w - derive).sum())
        sortie["rot_moteur"].append(np.nan if precedent is None else np.abs(w - precedent).sum())
        sortie["exces"].append(exces)
        sortie["borne"].append(borne)
        sortie["conditionnement"].append(cond)
        derive, precedent = suivant, w
    if len(sortie["dates"]) < 2:
        raise ValueError(f"{essai} : moins de deux périodes de détention complètes")
    return {cle: pd.DatetimeIndex(v) if cle == "dates" else np.array(v)
            for cle, v in sortie.items()}


def _tache(args):
    """Point d'entrée d'un processus fils (fonction de module : sérialisable)."""
    return calculer_serie(*args)


def calculer_series(p: pd.DataFrame, s2: pd.DataFrame, regl: Reglages, jobs: int = 1) -> dict:
    """{essai: {estimateur: série}} pour P, S1, S2 ; même résultat quel que soit ``jobs``."""
    echeance = time.time() + regl.duree_max
    essais = {"P": (p, True), "S1": (p, False), "S2": (s2, True)}
    cles = [(essai, nom) for essai in essais for nom in [*ESTIMATEURS, "1/N"]]
    taches = [(essais[e][0], e, nom, essais[e][1], regl, echeance) for e, nom in cles]
    if jobs > 1:
        pool = ProcessPoolExecutor(max_workers=jobs)
        try:
            resultats = list(pool.map(_tache, taches))
        finally:
            pool.shutdown(cancel_futures=True)
    else:
        resultats = [_tache(t) for t in taches]
    series: dict = {essai: {} for essai in essais}
    for (essai, nom), resultat in zip(cles, resultats):
        series[essai][nom] = resultat
    return series


# --------------------------------------------------------------------------- #
#  Mesures, bootstrap et verdicts                                             #
# --------------------------------------------------------------------------- #
def volatilite(rend: np.ndarray) -> float:
    """Écart-type (ddof=1) des rendements quotidiens avant coûts, annualisé, en % (§5)."""
    return float(np.std(np.ravel(rend), ddof=1) * math.sqrt(ANNEE) * 100.0)


def rotation(rot: np.ndarray) -> float:
    """Rotation annuelle en % : moyenne par rééquilibrage × 12, achat initial (NaN) exclu."""
    return float(np.nanmean(rot) * 12 * 100.0)


def mesures(serie: dict) -> dict:
    """Chiffres agrégés d'un (essai, estimateur)."""
    w = serie["poids"]
    leviers = np.abs(w).sum(axis=1)
    exces = serie["exces"][np.isfinite(serie["exces"])]
    cond = serie["conditionnement"][np.isfinite(serie["conditionnement"])]
    rot = rotation(serie["rot"])
    return {
        "volatilite": volatilite(serie["rend"]),
        "rotation": rot,
        "cout_annuel": rot * COUT_PB / 1e4,
        "volatilite_moteur": volatilite(serie["rend_moteur"]),
        "rotation_moteur": rotation(serie["rot_moteur"]),
        "n_effectif_moyen": float(np.mean(1.0 / (w ** 2).sum(axis=1))),
        "levier_brut_moyen": float(leviers.mean()),
        "levier_brut_max": float(leviers.max()),
        "exces_variance_max": float(exces.max()) if exces.size else float("nan"),
        "fenetres_borne": int(serie["borne"].sum()),
        "fenetres_sans_controle_optimalite": int(len(w) - exces.size),
        "conditionnement_median": float(np.median(cond)) if cond.size else float("nan"),
    }


def tirages_blocs(k: int, bloc: int, tirages: int, graine: int, lot: int = 1000):
    """Effectifs de chaque période dans les tirages, par lots (bootstrap circulaire par blocs).

    Les débuts de blocs sont tous tirés d'un coup (le découpage en lots ne change donc rien),
    puis la suite est tronquée à ``k`` périodes.
    """
    debuts = np.random.default_rng(graine).integers(0, k, size=(tirages, -(-k // bloc)))
    for a in range(0, tirages, lot):
        d = debuts[a:a + lot]
        indices = ((d[:, :, None] + np.arange(bloc)) % k).reshape(len(d), -1)[:, :k]
        decales = indices + k * np.arange(len(d))[:, None]
        yield np.bincount(decales.ravel(), minlength=k * len(d)).reshape(len(d), k).astype(float)


def intervalles(observe: np.ndarray, tires: np.ndarray) -> list[dict]:
    """§6 : ET, intervalles individuel et corrigé (quantile du maximum), écarts détectables.

    Deux séries identiques diffèrent au plus du dernier bit : une ET sous 1e-12 vaut zéro, pour
    ne pas faire entrer ce bruit dans le maximum des comparaisons.
    """
    observe = np.where(np.abs(observe) < 1e-12, 0.0, observe)
    et = tires.std(axis=0, ddof=1)
    nulle = et < 1e-12
    et = np.where(nulle, 0.0, et)
    t = np.where(nulle, 0.0, np.abs(tires - observe) / np.where(nulle, 1.0, et))
    c_ind = np.quantile(t, 0.95, axis=0)
    c_cor = float(np.quantile(t.max(axis=1), 0.95))
    return [{"ecart": float(e), "et": float(s),
             "individuel": [float(e - c * s), float(e + c * s)],
             "corrige": [float(e - c_cor * s), float(e + c_cor * s)],
             "detectable_individuel": float(2.8 * s),
             "detectable_corrige": float((c_cor + 0.84) * s)}
            for e, s, c in zip(observe, et, c_ind)]


def bootstrap(series: dict, bloc: int, regl: Reglages) -> dict:
    """Comparaisons appariées à la référence : mêmes tirages pour tous les estimateurs (§6).

    Statistiques suffisantes par période (n, somme, somme des carrés) : on rééchantillonne des
    périodes entières sans jamais recopier les rendements quotidiens.
    """
    noms = [REFERENCE, *[n for n in series if n != REFERENCE and n != "1/N"]]
    rend = [series[n]["rend"] for n in noms]
    jours = np.full(len(rend[0]), rend[0].shape[1], dtype=float)
    somme = np.column_stack([r.sum(axis=1) for r in rend])
    carres = np.column_stack([(r ** 2).sum(axis=1) for r in rend])
    rot = np.column_stack([series[n]["rot"] for n in noms])
    valide = np.isfinite(rot).astype(float)
    rot = np.nan_to_num(rot)
    vols, rots = [], []
    for effectifs in tirages_blocs(len(jours), bloc, regl.tirages, regl.graine):
        n = (effectifs @ jours)[:, None]
        s = effectifs @ somme
        variance = (effectifs @ carres - s ** 2 / n) / (n - 1)
        vols.append(np.sqrt(np.maximum(variance, 0.0) * ANNEE) * 100.0)
        rots.append(effectifs @ rot / (effectifs @ valide) * 12 * 100.0)
    sortie = {}
    for cle, tires, mesure, champ in (("volatilite", vols, volatilite, "rend"),
                                      ("rotation", rots, rotation, "rot")):
        tires = np.vstack(tires)
        observe = np.array([mesure(series[n][champ]) for n in noms])
        calcule = intervalles(observe[1:] - observe[0], tires[:, 1:] - tires[:, :1])
        sortie[cle] = dict(zip(noms[1:], calcule))
    for r in sortie["rotation"].values():
        r["exclut_zero"] = bool(r["corrige"][0] > 0 or r["corrige"][1] < 0)
    return sortie


def verdict_volatilite(bas: float, haut: float, seuil: float = SEUIL) -> str:
    """§7. Au-delà du seuil : strictement ; « entre −S et +S » : bornes comprises."""
    if bas > seuil:
        return "important (plus volatil)"
    if haut < -seuil:
        return "important (moins volatil)"
    if bas >= -seuil and haut <= seuil:
        return "négligeable"
    return f"{NON_CONCLUANT} ; {SENS}" if bas > 0 or haut < 0 else NON_CONCLUANT


def reponse_globale(verdicts: dict) -> tuple[str, list[str]]:
    """§7 : (« oui », « non, à ce seuil » ou indécis, comparaisons importantes)."""
    importants = [n for n, v in verdicts.items() if v.startswith("important")]
    if importants:
        return "oui", importants
    if all(v == "négligeable" for v in verdicts.values()):
        return "non, à ce seuil", []
    return NON_CONCLUANT, []


def resumer_essai(series: dict, essai: str, actifs: int, debut, regl: Reglages) -> dict:
    """Résumé d'un essai (ou d'une moitié de D) : mesures, repère et comparaisons."""
    dates = series[REFERENCE]["dates"]
    repere = mesures(series["1/N"])
    return {
        "role": ROLES[essai], "actifs": actifs, "fenetres": len(dates),
        "debut_estimation": str(debut.date()), "premiere_decision": str(dates[0].date()),
        "derniere_decision": str(dates[-1].date()),
        "estimateurs": {n: mesures(series[n]) for n in ESTIMATEURS},
        "repere_1_sur_n": {c: repere[c] for c in ("volatilite", "rotation", "volatilite_moteur",
                                                  "rotation_moteur")},
        "comparaisons": {f"bloc_{b}": bootstrap(series, b, regl) for b in BLOCS},
    }


def analyser(p: pd.DataFrame, s2: pd.DataFrame, regl: Reglages, jobs: int = 1) -> dict:
    """Tous les essais et la conclusion, sans aucune série quotidienne."""
    series = calculer_series(p, s2, regl, jobs)
    essais = {}
    for essai, panneau in (("P", p), ("S1", p), ("S2", s2)):
        essais[essai] = resumer_essai(series[essai], essai, panneau.shape[1], panneau.index[0],
                                      regl)
        essais[essai]["fin_donnees"] = str(panneau.index[-1].date())
    # D : mêmes poids que P, découpés selon la date de décision. La rotation garde sa valeur
    # réelle à la première période de la seconde moitié ; seul l'achat initial de P est exclu.
    avant = series["P"][REFERENCE]["dates"] < pd.Timestamp(regl.coupure_d)
    for essai, masque in (("D_avant", avant), ("D_depuis", ~avant)):
        if masque.sum() < 2:
            raise ValueError(f"{essai} : moins de deux périodes")
        moitie = {nom: {c: v[masque] for c, v in s.items()} for nom, s in series["P"].items()}
        debut = p.index[p.index.get_loc(moitie[REFERENCE]["dates"][0]) - regl.estimation]
        essais[essai] = resumer_essai(moitie, essai, p.shape[1], debut, regl)

    verdicts = {}
    for bloc in BLOCS:
        for nom, c in essais["P"]["comparaisons"][f"bloc_{bloc}"]["volatilite"].items():
            c["verdict"] = verdict_volatilite(*c["corrige"])
            verdicts.setdefault(nom, {})[f"bloc_{bloc}"] = c["verdict"]
    globale, importants = reponse_globale({n: v[f"bloc_{BLOCS[0]}"] for n, v in verdicts.items()})
    return {"essais": essais,
            "conclusion": {"seuil": SEUIL, "essai": "P", "bloc": BLOCS[0], "verdicts": verdicts,
                           "reponse_globale": globale, "importantes": importants}}


# --------------------------------------------------------------------------- #
#  Sorties                                                                    #
# --------------------------------------------------------------------------- #
def _arrondir(x):
    """6 décimales, NaN et infinis → null, jamais de −0.0 : JSON stable octet pour octet."""
    if isinstance(x, dict):
        return {k: _arrondir(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_arrondir(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), 6) + 0.0 if math.isfinite(x) else None
    return x


def differences(ancien, nouveau, chemin: str = "") -> list[str]:
    """Différences entre deux résultats, une ligne par valeur."""
    if isinstance(ancien, dict) and isinstance(nouveau, dict):
        return [d for k in sorted(set(ancien) | set(nouveau))
                for d in differences(ancien.get(k, "(absent)"), nouveau.get(k, "(absent)"),
                                     f"{chemin}.{k}" if chemin else k)]
    if isinstance(ancien, list) and isinstance(nouveau, list) and len(ancien) == len(nouveau):
        return [d for i, (a, b) in enumerate(zip(ancien, nouveau))
                for d in differences(a, b, f"{chemin}[{i}]")]
    return [] if ancien == nouveau else [f"{chemin} : {ancien!r} → {nouveau!r}"]


def _f(x, n: int = 3) -> str:
    return "—" if x is None else f"{x:.{n}f}"


def _ic(c: dict, cle: str) -> str:
    return f"[{_f(c[cle][0])} ; {_f(c[cle][1])}]"


def tableaux(res: dict) -> str:
    """Tableaux Markdown, tirés du seul contenu de resultats.json."""
    out = ["# Estimation de Σ et variance minimale — résultats", ""]
    if res["version"] == "autre-version":
        out += [f"**{AVIS_VERSION}**", ""]
    out += [f"Données : {', '.join(d['nom'] for d in res['donnees'].values())}. Volatilité en % "
            "par an (avant coûts), rotation et coût en % par an, écarts = estimateur − "
            f"{REFERENCE}.", ""]
    conclusion = res["conclusion"]
    out += [f"## Conclusion (essai P, intervalle corrigé, bloc de 6, seuil {SEUIL} point)", "",
            f"**Réponse : {conclusion['reponse_globale']}**"
            + (f" ({', '.join(conclusion['importantes'])})" if conclusion["importantes"] else ""),
            "", "| Comparaison | Verdict (bloc 6) | Blocs de sensibilité différents |",
            "|---|---|---|"]
    for nom, v in conclusion["verdicts"].items():
        autres = [f"{b.replace('_', ' ')} : {t}" for b, t in v.items() if t != v["bloc_6"]]
        out.append(f"| {nom} | {v['bloc_6']} | {' ; '.join(autres) or '—'} |")
    for essai, e in res["essais"].items():
        out += ["", f"## Essai {essai} ({e['role']}) — {e['actifs']} secteurs, {e['fenetres']} "
                f"périodes, décisions du {e['premiere_decision']} au {e['derniere_decision']}", "",
                "| Estimateur | Vol. | Rotation | Coût 10 pb | Vol. moteur | Rot. moteur "
                "| N effectif | Levier moy. / max | Excès max | Bornes | Sans contrôle "
                "| Cond. médian |", "|---" * 12 + "|"]
        for nom, m in e["estimateurs"].items():
            pire = m["exces_variance_max"]  # 0 n'est ici que l'arrondi à 6 décimales
            exces = "—" if pire is None else "< 1e-6" if abs(pire) < 1e-6 else f"{pire:.1e}"
            out.append(
                f"| {nom} | {_f(m['volatilite'])} | {_f(m['rotation'], 1)} | "
                f"{_f(m['cout_annuel'])} | {_f(m['volatilite_moteur'])} | "
                f"{_f(m['rotation_moteur'], 1)} | {_f(m['n_effectif_moyen'], 1)} | "
                f"{_f(m['levier_brut_moyen'], 2)} / {_f(m['levier_brut_max'], 2)} | {exces} | "
                f"{m['fenetres_borne']} | {m['fenetres_sans_controle_optimalite']} | "
                f"{_f(m['conditionnement_median'], 0)} |")
        r = e["repere_1_sur_n"]
        out.append(f"| 1/N (repère) | {_f(r['volatilite'])} | {_f(r['rotation'], 1)} | — | "
                   f"{_f(r['volatilite_moteur'])} | {_f(r['rotation_moteur'], 1)} "
                   "| — | — | — | — | — | — |")
        for bloc in BLOCS:
            for cle, unite in (("volatilite", "points de volatilité"),
                               ("rotation", "points de rotation")):
                out += ["", f"### {essai}, bloc {bloc} : écarts de {cle} ({unite})", "",
                        "| Estimateur | Écart | ET | IC 95 % individuel | IC 95 % corrigé "
                        "| Détectable ind. / corr. | Lecture |", "|---" * 7 + "|"]
                for nom, c in e["comparaisons"][f"bloc_{bloc}"][cle].items():
                    if cle == "rotation":
                        lecture = "exclut zéro" if c["exclut_zero"] else "n'exclut pas zéro"
                    else:
                        lecture = c.get("verdict", "—")
                    out.append(f"| {nom} | {_f(c['ecart'])} | {_f(c['et'])} | "
                               f"{_ic(c, 'individuel')} | {_ic(c, 'corrige')} | "
                               f"{_f(c['detectable_individuel'])} / "
                               f"{_f(c['detectable_corrige'])} | {lecture} |")
    p, s1 = res["essais"]["P"]["estimateurs"], res["essais"]["S1"]["estimateurs"]
    out += ["", "## Chiffres pour les hypothèses", "",
            "H1 : écarts Ledoit-Wolf et OAS de l'essai P (ci-dessus)."]
    for titre, cle in (("H2 : rotation dans P, décroissante", "rotation"),
                       ("H3 : volatilité dans P, décroissante", "volatilite")):
        classement = sorted(p, key=lambda n: -p[n][cle])
        out += ["", titre + " : " + ", ".join(f"{n} {_f(p[n][cle])}" for n in classement) + "."]
    out += ["", "H4 : écart de volatilité sans → avec ventes à découvert : " + ", ".join(
        f"{n} {_f(p[n]['volatilite'] - p[REFERENCE]['volatilite'])} → "
        f"{_f(s1[n]['volatilite'] - s1[REFERENCE]['volatilite'])}" for n in COMPARES) + ".", ""]
    return "\n".join(out)


# --------------------------------------------------------------------------- #
#  Commandes                                                                  #
# --------------------------------------------------------------------------- #
def importer(zip49, zip30, date: str, racine, regl: Reglages = Reglages()) -> int:
    """Écrit les deux snapshots et affiche les contrôles d'intégrité (§2), sans aucun calcul."""
    lus = {"french49": (zip49, *lire_zip(zip49, regl.n49)),
           "french30": (zip30, *lire_zip(zip30, regl.n30))}
    for prefixe, (chemin, table, sha) in lus.items():
        nom = f"{prefixe}_{date}"
        manifest = save_snapshot(
            table, nom, racine, source="Kenneth R. French Data Library, Average Value Weighted "
            f"Returns -- Daily, {Path(chemin).name}, sha256 du zip {sha}")
        manque = table.isna()
        print(f"{nom} : {table.shape[0]} séances × {table.shape[1]} séries, du "
              f"{table.index[0].date()} au {table.index[-1].date()} ; dates triées, sans doublon")
        print(f"  empreinte {manifest.sha256} ; zip {sha}")
        print(f"  manquants : {int(manque.to_numpy().sum())} ; bornes : "
              f"min {np.nanmin(table.to_numpy()):.6f}, max {np.nanmax(table.to_numpy()):.6f}")
        if manque.to_numpy().any():
            derniere = manque.index[manque.any(axis=1)][-1]
            print(f"  dernier manquant : {derniere.date()} "
                  f"({', '.join(manque.columns[manque.loc[derniere]])})")
    p, s2 = panneaux(lus["french49"][1], lus["french30"][1], regl)
    print(f"Début de P : {p.index[0].date()} (fin {p.index[-1].date()})")
    avant_p = lus["french49"][1].loc[lambda x: x.index < p.index[0]]
    apres_complet = avant_p.loc[avant_p.notna().all(axis=1).cummax()]
    sautes = apres_complet.loc[apres_complet.isna().any(axis=1)]
    if len(sautes):
        print("Trous sautés par P après la première date complète :")
        for jour, ligne in sautes.iterrows():
            print(f"  {jour.date()} : {', '.join(ligne.index[ligne.isna()])}")
    print(f"S2 : du {s2.index[0].date()} au {s2.index[-1].date()}")
    if p.index[-1] < pd.Timestamp(regl.derniere_seance):
        print(f"ATTENTION : les données s'arrêtent avant le {regl.derniere_seance}")
    return 0


def calculer(args, regl: Reglages) -> int:
    """Relit les données, calcule, écrit resultats.json et tableaux.md, compare si demandé."""
    racine = Path(args.racine)
    # Une autre version a son propre dossier : elle n'écrase pas les résultats de l'étude.
    dossier = "etude_sigma_french" + ("_autre_version" if args.autre_version else "")
    sortie = Path(args.sortie) if args.sortie else racine / "results" / dossier
    reference = None
    if args.comparer:
        if Path(args.comparer).resolve() == (sortie / "resultats.json").resolve():
            raise ValueError("--comparer désigne le fichier qui serait écrasé : changer --sortie")
        reference = json.loads(Path(args.comparer).read_text(encoding="utf-8"))
    tables, donnees = [], {}
    if args.autre_version:
        if not (args.zip49 and args.zip30) or args.date:
            raise ValueError("--autre-version demande --zip49 et --zip30, sans --date")
        print(AVIS_VERSION)
        for prefixe, chemin, n in (("french49", args.zip49, regl.n49),
                                   ("french30", args.zip30, regl.n30)):
            table, sha = lire_zip(chemin, n)
            tables.append(table)
            donnees[prefixe] = {"nom": Path(chemin).name, "sha256": sha}
    else:
        if not args.date or args.zip49 or args.zip30:
            raise ValueError("calculer demande --date (ou --zip49, --zip30 et --autre-version)")
        for prefixe, n in (("french49", regl.n49), ("french30", regl.n30)):
            nom = f"{prefixe}_{args.date}"
            table = load_snapshot(nom, racine)
            if table.shape[1] != n:
                raise ValueError(f"{nom} : {table.shape[1]} séries, attendu {n}")
            tables.append(table)
            donnees[prefixe] = {"nom": nom, "sha256": prices_sha256(table)}
    p, s2 = panneaux(*tables, regl)
    if not args.autre_version and p.index[-1] < pd.Timestamp(regl.derniere_seance):
        raise ValueError(f"données arrêtées le {p.index[-1].date()}, avant la dernière séance "
                         f"attendue ({regl.derniere_seance})")
    depart = time.time()
    res = {"version": "autre-version" if args.autre_version else "snapshot", "donnees": donnees,
           "reglages": {"tirages": regl.tirages, "graine": regl.graine, "blocs": list(BLOCS),
                        "estimation": regl.estimation, "detention": regl.detention},
           **analyser(p, s2, regl, args.jobs)}
    texte = json.dumps(_arrondir(res), ensure_ascii=False, indent=2, sort_keys=True,
                       allow_nan=False) + "\n"
    res = json.loads(texte)
    sortie.mkdir(parents=True, exist_ok=True)
    (sortie / "resultats.json").write_text(texte, encoding="utf-8")
    # L'ordre des estimateurs du protocole, perdu par le tri des clés, est rétabli à l'affichage.
    (sortie / "tableaux.md").write_text(tableaux(_ordonner(res)), encoding="utf-8")
    print(f"Écrit : {sortie / 'resultats.json'} et tableaux.md ({time.time() - depart:.0f} s)")
    print(f"Réponse (essai P) : {res['conclusion']['reponse_globale']}")
    if reference is None:
        return 0
    ecarts = differences(reference, res)
    print("\n".join(ecarts) if ecarts else "identiques")
    return 1 if ecarts else 0


def _ordonner(x):
    """Remet les clés connues (estimateurs, essais, blocs) dans l'ordre du protocole."""
    if not isinstance(x, dict):
        return x
    ordre = [*ESTIMATEURS, *ROLES, *[f"bloc_{b}" for b in BLOCS]]
    cles = sorted(x, key=lambda k: ordre.index(k) if k in ordre else len(ordre))
    return {k: _ordonner(x[k]) for k in cles}


def main(argv=None, regl: Reglages = Reglages()) -> int:
    """Code de sortie : 0 succès, 1 différences avec --comparer, 2 arrêt."""
    parser = argparse.ArgumentParser(description="Étude Σ sur les secteurs de French.")
    sous = parser.add_subparsers(dest="commande", required=True)
    imp = sous.add_parser("importer", help="zips → snapshots datés")
    imp.add_argument("--zip49", required=True)
    imp.add_argument("--zip30", required=True)
    imp.add_argument("--date", required=True)
    cal = sous.add_parser("calculer", help="snapshots → resultats.json et tableaux.md")
    cal.add_argument("--date")
    cal.add_argument("--zip49")
    cal.add_argument("--zip30")
    cal.add_argument("--autre-version", action="store_true")
    cal.add_argument("--jobs", type=int, default=1)
    cal.add_argument("--sortie")
    cal.add_argument("--comparer")
    for p in (imp, cal):
        p.add_argument("--racine", default=str(REPO))
    args = parser.parse_args(argv)
    try:
        if args.commande == "importer":
            return importer(args.zip49, args.zip30, args.date, args.racine, regl)
        return calculer(args, regl)
    except (RuntimeError, ValueError, OSError, zipfile.BadZipFile) as exc:
        print(f"ARRÊT : {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
