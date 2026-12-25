"""Exemple B-045 : simulation par blocs et tests de crise, sur les snapshots locaux, hors ligne.

    python scripts/exemple_stress.py [--racine DÉPÔT] [--sortie FICHIER.md]

`--racine` : dépôt qui contient `data_cache/` et `data/manifests/` (lecture seule). Les poids sont
estimés sur 504 séances, STRICTEMENT AVANT les périodes rejouées ou simulées. Les secteurs de
Kenneth French servent seulement à 2008, absent des prix yfinance ; données non redistribuables,
donc seuls des agrégats sont écrits. Description du risque passé : ni prévision, ni conseil.
"""
from __future__ import annotations

import os
import sys

if __name__ == "__main__":
    for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                      "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(_variable, "1")

import argparse
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for _dossier in (REPO / "scripts", REPO):
    if str(_dossier) not in sys.path:
        sys.path.insert(0, str(_dossier))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from recalcul_readme import ignore_before_listing  # noqa: E402

import portfolio_lab as pl  # noqa: E402

PRIX, SECTEURS = "yfinance_2026-12-23", "french49_2026-12-24"
ESTIMATION, W_MAX = 504, 0.10
LIMITES = """- Description de l'historique, **pas une prévision ni un conseil**. Aucune stratégie n'est déclarée meilleure.
- L'erreur de simulation ne couvre que le nombre fini de trajectoires, pas l'historique court.
- Titres du S&P 500 d'aujourd'hui (biais de survivance) : pertes passées sous-estimées.
- Dates de crise choisies après coup. Chocs : loi normale, queues trop fines."""


def poids(returns: pd.DataFrame) -> dict[str, pd.Series]:
    """Trois portefeuilles sans vente à découvert, plafond de 10 % ; μ n'intervient pas."""
    names, zeros = returns.columns, np.zeros(returns.shape[1])
    cov = pl.LedoitWolfCovariance().estimate(returns) * 252
    solve = {"objective": "min_variance", "long_only": True, "w_max": W_MAX}
    out = {"1/N": np.full(len(names), 1 / len(names)),
           "Variance minimale": pl.CVXPYOptimizer().solve(zeros, np.asarray(cov), **solve),
           "CVaR minimale": pl.CVaROptimizer(returns, 0.95).solve(zeros, np.asarray(cov), **solve)}
    return {k: pd.Series(np.asarray(w, dtype=float), index=names) for k, w in out.items()}


def crises(data: pd.DataFrame, portefeuilles: dict, choix: dict, **kwargs) -> pd.DataFrame:
    tables = {n: pl.replay_crises(data, w, choix, **kwargs) for n, w in portefeuilles.items()}
    return pd.concat(tables, names=["Portefeuille", "Crise"]).reset_index().set_index("Portefeuille")


def construire(racine: Path, n_paths: int = 5000) -> str:
    bruts, note = ignore_before_listing(pl.load_snapshot(PRIX, racine))
    complets = bruts.columns[bruts.notna().all()]
    ecartes = sorted(set(bruts.columns) - set(complets))
    returns = pl.period_returns(bruts[complets], bruts.index[0], bruts.index[-1])
    avant, apres = returns.iloc[:ESTIMATION], returns.iloc[ESTIMATION:]
    portefeuilles = poids(avant)

    with tempfile.TemporaryDirectory() as tmp:
        rep = pl.RunReport("stress", results_dir=tmp, title="B-045 — Exemple de simulation et de tests de crise")
        manifest = next(m for m in pl.list_snapshots(racine) if m.name == PRIX)
        rep.capture(snapshot=manifest, extra={
            "Titres": f"{len(complets)} cotés sans trou sur toute la période ; {len(ecartes)} "
                      f"écartés : {', '.join(ecartes)}.{note}",
            "Poids estimés sur": f"{avant.index[0].date()} → {avant.index[-1].date()}",
            "Simulation et chocs sur": f"{apres.index[0].date()} → {apres.index[-1].date()} "
                                       f"({len(apres)} séances)",
            "Réglages": f"{n_paths} trajectoires, horizon 252 séances, blocs circulaires de "
                        "21, retour aux cibles toutes les 21 séances, frais 10 pb, graine 42"})
        rep.section("Limites, à lire avec les chiffres", LIMITES)

        rep.section("Simulation à un an", "Capital de départ 1,0. VaR et CVaR en part "
                    "du capital de départ ; perte maximale en part du plus haut atteint.")
        for recentre, titre in ((True, "Moyenne passée retirée (par défaut)"),
                                (False, "Moyenne passée gardée : hausse de titres survivants, à ne "
                                        "pas lire comme un rendement attendu")):
            blocs = {n: pl.simulate_portfolio(apres, w, n_paths=n_paths, recenter=recentre).summary()
                     for n, w in portefeuilles.items()}
            table = pd.concat({n: b.apply(lambda r: f"{r.iloc[0]:.3f} ± {r.iloc[1]:.3f}", axis=1)
                               for n, b in blocs.items()}, axis=1)
            rep.add_table(titre, table, round_to=None, note="valeur ± erreur-type de simulation")
        sensibilite = {f"bloc de {b}": pl.simulate_portfolio(
            apres, portefeuilles["1/N"], n_paths=n_paths, block_length=b).summary()["valeur"]
            for b in (1, 5, 21, 63)}
        rep.add_table("1/N : effet de la longueur de bloc", pd.DataFrame(sensibilite), round_to=3,
                      note="bloc de 1 = tirage indépendant, sans dépendance dans le temps")

        rep.section("Rejeu de crises", "De clôture à clôture, frais d'achat compris.")
        rep.add_table("Titres du S&P 500", crises(bruts[complets], portefeuilles,
                                                  pl.HISTORICAL_CRISES), round_to=1)
        secteurs = pl.load_snapshot(SECTEURS, racine)  # déjà des rendements, pas des prix
        debut = pd.Timestamp(pl.HISTORICAL_CRISES["Crise financière 2008"][0])
        veille = secteurs.loc[:debut].iloc[-ESTIMATION:]
        rep.add_table("49 secteurs de Kenneth French, 2008 seulement", crises(
            secteurs, poids(veille), {"Crise financière 2008":
                                      pl.HISTORICAL_CRISES["Crise financière 2008"]},
            kind="returns"), round_to=1,
            note=f"poids estimés du {veille.index[0].date()} au {veille.index[-1].date()} ; "
                 f"snapshot {SECTEURS} ; à ne pas comparer aux titres ci-dessus")

        rep.section("Chocs hypothétiques à un mois (21 séances)",
                    "Loi normale de moyenne nulle, covariance empirique de la période simulée.")
        for nom, w in portefeuilles.items():
            rep.add_table(nom, pl.shock_table(apres.cov(), w, horizon=21), round_to=2)
        texte = rep.to_markdown()
    return "\n".join(ligne for ligne in texte.splitlines()
                     if not ligne.startswith(("- **Run**", "- **Généré le**"))) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--racine", type=Path, default=REPO)
    parser.add_argument("--sortie", type=Path)
    args = parser.parse_args()
    texte = construire(args.racine)
    if args.sortie:
        args.sortie.write_text(texte, encoding="utf-8")
    else:
        print(texte)


if __name__ == "__main__":
    main()
