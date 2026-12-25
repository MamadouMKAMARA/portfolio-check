"""Écrit les résultats fournis avec l'outil (hors ligne, environ 4 minutes).

    python -m outil.precalculer

Demande les cours (`data_cache/`, hors git). Sortie : `outil/web/donnees/`, sans aucun cours.
"""
from __future__ import annotations

import os

if __name__ == "__main__":  # un fil par processus, à fixer avant l'import de numpy
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(_v, "1")

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from outil import calculs as c
from outil import crises as k
from outil.conclure import peut_on_conclure, preparer_prix, strategies_simples

SORTIE = c.RACINE / "outil" / "web" / "donnees"
PLAFONDS, FRAIS = (0.05, 0.10, 0.20), (0.0, 10.0, 30.0)
HORIZONS, BLOCS = (21, 63, 126, 252), (1, 5, 21, 63)
VOLS, CORRS = (1.0, 1.5, 2.0, 3.0, 4.0), (0.0, 0.25, 0.5, 0.75, 1.0)
CLASSES = np.arange(-60, 62, 2.0)


def cellule(plafond: float, frais: float) -> dict:
    return c.calculer(c.Reglages(plafond=plafond, frais=frais), *c.charger())


def resultats() -> dict:
    """La grille : 6 méthodes × 3 plafonds × 3 niveaux de frais."""
    out = {"meta": {}, "runs": {}, "poids": {}}
    grille = [(p, f) for p in PLAFONDS for f in FRAIS]
    with ProcessPoolExecutor(4) as ex:
        for x in ex.map(cellule, *zip(*grille)):
            out["meta"].update(x["meta"])
            out["runs"].update(x["runs"])
            out["poids"].update(x["poids"])
    p = [v["test"]["p_value"] for v in out["runs"].values() if v["test"]]
    out["meta"].update(reglages=c.asdict(c.Reglages()), plafonds=PLAFONDS, frais=FRAIS, origine="fournis",
                       snapshot=c.SNAPSHOT, sha=c.manifeste().sha256,
                       tests={"nombre": len(p), "p_min": min(p), "concluants": sum(v < 0.05 for v in p)})
    return out


def conclure() -> dict:
    """Trois stratégies simples comparées deux à deux (`conclure.py`, sans AMCR ni SW)."""
    brut = pd.read_parquet(c.RACINE / "data_cache" / f"{c.SNAPSHOT}.parquet")
    cours = preparer_prix(brut)
    st = strategies_simples(cours)
    s = list(st.values())
    out = {"noms": ["1/N", "Inverse volatilité", "Moitié la moins volatile"], "paires": {},
           "titres": int(cours.shape[1]),
           "debut": str(s[0].index[0].date()), "fin": str(s[0].index[-1].date())}
    for a, b in ((1, 0), (2, 0), (2, 1)):
        t = peut_on_conclure(s[a], s[b])
        out["paires"][f"{a}|{b}"] = {k: c.arrondi(t[k], 5) for k in ("gap", "se", "p_value", "mde", "rho")} | {
            "n": t["n_obs"], **{n: c.arrondi(x.mean() / x.std(ddof=1) * np.sqrt(252))
                                for n, x in (("sa", s[a]), ("sb", s[b]))}}
    return out


def crises() -> dict:
    """Simulation par blocs, crises rejouées et chocs (`crises.py`, B-045)."""

    def valeur(v):
        return c.arrondi(v, 2) if isinstance(v, (int, float, np.number)) else str(v)

    r = k.stress_inputs().returns
    out = {"portefeuilles": k.STRESS_PORTFOLIOS,
           "titres": r.shape[1], "debut": str(r.index[0].date()), "fin": str(r.index[-1].date()),
           "horizons": HORIZONS, "blocs": BLOCS, "vols": VOLS, "corrs": CORRS,
           "classes": CLASSES.tolist(), "simulation": {}, "crises": {}, "chocs": {}}
    for p in k.STRESS_PORTFOLIOS:
        for h in HORIZONS:
            for b in BLOCS:
                s = k.stress_simulation(p, h, b, True)
                t = s["summary"]
                out["simulation"][f"{p}|{h}|{b}"] = {
                    "histo": np.histogram(np.clip(s["losses"], CLASSES[0], CLASSES[-1]), CLASSES)[0].tolist(),
                    "lignes": {str(i): [valeur(v) for v in x] for i, x in zip(t.index, t.to_numpy())}}
        t = k.stress_replays(p)
        out["crises"][p] = [{"nom": str(i), "rejouee": x["Statut"] == "rejouée", "debut": str(x["Début"]),
                             "fin": str(x["Fin"]), "baisse": valeur(x["Perte maximale (%)"]),
                             "pire_jour": valeur(x["Pire jour (%)"])} for i, x in t.iterrows()]
        for v in VOLS:
            for co in CORRS:
                t = k.stress_shock(p, v, co)
                out["chocs"][f"{p}|{v:g}|{co:g}"] = [c.arrondi(x) for x in t["VaR (%)"]]
    return out


def ecrire(chemin: Path, donnees: dict) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(json.dumps(donnees, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n",
                      encoding="utf-8")
    print(f"{chemin.relative_to(c.RACINE)} : {chemin.stat().st_size // 1024} Ko")


def main() -> None:
    if not c.cours_presents():
        raise SystemExit(f"Cours absents : data_cache/{c.SNAPSHOT}.parquet")
    ecrire(SORTIE / "analyses.json", {"conclure": conclure(), "crises": crises()})
    ecrire(SORTIE / "resultats.json", resultats())


if __name__ == "__main__":
    main()
