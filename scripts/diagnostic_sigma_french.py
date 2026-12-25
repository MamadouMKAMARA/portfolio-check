"""Étude Σ : constats après coup, hors protocole, sans effet sur la conclusion.
    python scripts/diagnostic_sigma_french.py --date AAAA-MM-JJ [--racine R] [--jobs n]
Écrit docs/etudes/sigma_french_resultats/diagnostic.md : agrégats seulement, sortie déterministe.
"""
import os
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_variable, "1")  # un seul fil BLAS, avant l'import de numpy

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import etude_sigma_french as etude  # noqa: E402
import numpy as np  # noqa: E402
from etude_sigma_french import (COMPARES, ESTIMATEURS, REFERENCE, REPO,  # noqa: E402
                                Reglages, calculer_serie, load_snapshot, panneaux, volatilite)

EWMA, CONSTANTE = "EWMA λ=0.94", "Corr. constante"
PHASES, RETIREES = (0, 3, 6, 9, 12, 15, 18), 10
RESULTATS = Path("docs/etudes/sigma_french_resultats")
DECENNIES = ((1972, 1979), (1980, 1989), (1990, 1999), (2000, 2009), (2010, 2019), (2020, 2026))
VERDICTS = {"important (plus volatil)": "Important +", "important (moins volatil)": "Important −",
            "négligeable": "Négligeable", etude.NON_CONCLUANT: "Non concluant",
            f"{etude.NON_CONCLUANT} ; {etude.SENS}": "Non concluant, sens établi"}


def plus_gros(poids: np.ndarray, noms, n: int) -> list[tuple[str, float]]:
    """Les n plus gros poids, en %, par ordre décroissant."""
    return [(noms[i], 100.0 * poids[i]) for i in np.argsort(-poids, kind="stable")[:n]]


def periodes_dominantes(serie: dict, noms, n: int = 4) -> list[str]:
    """Les n périodes de plus grande part ; écarts à la moyenne de toute la série."""
    carres = ((serie["rend"] - serie["rend"].mean()) ** 2).sum(axis=1)
    parts = 100.0 * carres / carres.sum()
    lignes = ["| Date de décision | Part (%) | 3 plus gros poids (%) |", "|---|---:|---|"]
    for i in np.argsort(-parts, kind="stable")[:n]:
        gros = ", ".join(f"{nom} {w:.1f}" for nom, w in plus_gros(serie["poids"][i], noms, 3))
        lignes.append(f"| {serie['dates'][i].date()} | {parts[i]:.1f} | {gros} |")
    return lignes


def entete(colonnes: list[str]) -> list[str]:
    """En-tête d'un tableau Markdown, première colonne à gauche."""
    return ["| " + " | ".join(colonnes) + " |", "|---" + "|---:" * (len(colonnes) - 1) + "|"]


def ecarts(rend: dict, garde=slice(None)) -> dict:
    """Écart de volatilité avec Empirique, en points, sur les rendements retenus par ``garde``."""
    reference = volatilite(rend[REFERENCE].ravel()[garde])
    return {n: volatilite(rend[n].ravel()[garde]) - reference for n in COMPARES}


def phases(series: dict, regl: Reglages) -> list[str]:
    """Point 3 : écarts, intervalles corrigés et verdicts de P selon la phase de la grille."""
    res = {k: etude.bootstrap(series[k], etude.BLOCS[0], regl)["volatilite"] for k in PHASES}
    publie = json.loads((REPO / RESULTATS / "resultats.json").read_text(encoding="utf-8"))
    publie = publie["essais"]["P"]["comparaisons"][f"bloc_{etude.BLOCS[0]}"]["volatilite"]
    for nom in COMPARES:
        if not abs(res[0][nom]["ecart"] - publie[nom]["ecart"]) <= 1e-6:
            raise RuntimeError(f"contrôle k = 0 : {nom} diffère de resultats.json")
    verdict = {(k, n): etude.verdict_volatilite(*res[k][n]["corrige"])
               for k in PHASES for n in COMPARES}
    periodes = ", ".join(f"{k} : {len(series[k][REFERENCE]['dates'])}" for k in PHASES)
    out = ["", "## 3. Essai P : phase de la grille", "",
           f"Les k premières séances du panneau sont retirées, k = {', '.join(map(str, PHASES))}. "
           f"Périodes par k : {periodes}. Intervalle corrigé à 95 % (bootstrap de l'étude, bloc "
           f"{etude.BLOCS[0]}) pour les 7 comparaisons d'une phase, non corrigé pour le nombre de "
           "phases. k = 0 redonne les écarts de resultats.json (contrôlé).", "",
           "Écarts avec Empirique en points ; les 5 dernières colonnes comptent les phases.", "",
           *entete(["Estimateur", "Écart min", "Écart max", *VERDICTS.values()])]
    for nom in COMPARES:
        e = [res[k][nom]["ecart"] for k in PHASES]
        comptes = [str(sum(verdict[k, nom] == v for k in PHASES)) for v in VERDICTS]
        out.append(f"| {nom} | {min(e):+.3f} | {max(e):+.3f} | {' | '.join(comptes)} |")
    for nom in (EWMA, CONSTANTE):
        colonnes = entete(["k", "Écart", "Intervalle corrigé", "Verdict"])
        out += ["", f"### {nom}, détail par phase", "", *colonnes]
        for k in PHASES:
            bas, haut = res[k][nom]["corrige"]
            out.append(f"| {k} | {res[k][nom]['ecart']:+.3f} | [{bas:+.3f} ; {haut:+.3f}] | "
                       f"{VERDICTS[verdict[k, nom]]} |")
    return out


def sans_extremes(series: dict, s2, regl: Reglages) -> list[str]:
    """Point 4 : écarts de S2 avec et sans les séances extrêmes de l'EWMA λ=0.94."""
    rend = {n: series[n]["rend"] for n in ESTIMATEURS}
    garde = np.ones(rend[EWMA].size, dtype=bool)
    garde[np.argsort(-np.abs(rend[EWMA].ravel()), kind="stable")[:RETIREES]] = False
    jours = s2.index[regl.estimation:regl.estimation + garde.size]
    retirees = ", ".join(str(j.date()) for j in jours[~garde])
    avec, sans = ecarts(rend), ecarts(rend, garde)
    out = ["", f"## 4. Essai S2 : sans les {RETIREES} séances extrêmes", "",
           f"Règle : parmi les {garde.size} séances hors échantillon de S2, on retire les "
           f"{RETIREES} où la valeur absolue du rendement quotidien du portefeuille {EWMA} est la "
           "plus grande (à égalité, la plus ancienne d'abord). Les mêmes séances sont retirées "
           "pour les 8 portefeuilles. Les poids ne sont pas recalculés ; la volatilité (écart-type"
           f", ddof=1, × √{etude.ANNEE}) porte sur les séances restantes.", "",
           f"Séances retirées : {retirees}.", "",
           *entete(["Estimateur", "Écart, toutes les séances", f"Écart sans les {RETIREES}"])]
    return out + [f"| {n} | {avec[n]:+.3f} | {sans[n]:+.3f} |" for n in COMPARES]


def decennies(series: dict) -> list[str]:
    """Point 5 : écarts de P par décennie de la date de décision."""
    annees = series[REFERENCE]["dates"].year
    masques = [(annees >= a) & (annees <= b) for a, b in DECENNIES]
    colonnes = [ecarts({n: series[n]["rend"][m] for n in ESTIMATEURS}) for m in masques]
    out = ["", "## 5. Essai P : écarts par décennie de décision", "",
           "Écarts de volatilité avec Empirique, en points, sans intervalle (k = 0).", "",
           *entete(["Estimateur", *[f"{a}-{b}" for a, b in DECENNIES]])]
    out.append(f"| Périodes | {' | '.join(str(m.sum()) for m in masques)} |")
    return out + [f"| {n} | " + " | ".join(f"{c[n]:+.3f}" for c in colonnes) + " |"
                  for n in COMPARES]


def rapport(p, s2, regl: Reglages, date: str, jobs: int) -> str:
    """Contenu Markdown du diagnostic (essais P et S2, ventes à découvert interdites)."""
    cles = [(k, n) for k in PHASES for n in ESTIMATEURS] + [("S2", n) for n in ESTIMATEURS]
    taches = [(s2, "S2", n) if k == "S2" else (p.iloc[k:], "P", n) for k, n in cles]
    series: dict = {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        longs, reglages = [True] * len(cles), [regl] * len(cles)
        for (k, n), serie in zip(cles, pool.map(calculer_serie, *zip(*taches), longs, reglages)):
            series.setdefault(k, {})[n] = serie
    serie = series[0][REFERENCE]
    gros = plus_gros(serie["poids"].mean(axis=0), p.columns, 6)
    out = ["# Étude Σ — constats après coup, hors protocole, sans effet sur la conclusion", "",
           f"Données French du {date}. Ventes à découvert interdites.", "",
           "## 1. Essai P, covariance empirique : 6 secteurs les plus détenus", "",
           f"Poids cible moyen sur {len(serie['dates'])} périodes.", "",
           "| Secteur | Poids cible moyen (%) |", "|---|---:|",
           *[f"| {nom} | {w:.1f} |" for nom, w in gros]]
    out += ["", "## 2. Essai S2 : périodes de détention dominantes", "", "Part de chaque période "
            "dans la somme, sur toute la série hors échantillon, des (rendement quotidien − "
            "moyenne globale)²."]
    for nom in (EWMA, REFERENCE):
        serie = series["S2"][nom]
        titre = f"### {nom} ({len(serie['dates'])} périodes)"
        out += ["", titre, "", *periodes_dominantes(serie, s2.columns)]
    out += phases(series, regl) + sans_extremes(series["S2"], s2, regl) + decennies(series[0])
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    """Code de sortie : 0 succès, 2 arrêt."""
    parser = argparse.ArgumentParser(description="Constats après coup sur l'étude Σ.")
    parser.add_argument("--date", required=True)
    parser.add_argument("--racine", default=str(REPO))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args(argv)
    regl = Reglages()
    try:
        tables = [load_snapshot(f"french{n}_{args.date}", args.racine) for n in (49, 30)]
        texte = rapport(*panneaux(*tables, regl), regl, args.date, args.jobs)
        sortie = Path(args.racine) / RESULTATS
        sortie.mkdir(parents=True, exist_ok=True)
        (sortie / "diagnostic.md").write_text(texte, encoding="utf-8")
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"ARRÊT : {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
