"""Outil web (B-073) : refus, calcul sur données synthétiques, API sans réseau, fichiers fournis."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pandas as pd
import pytest

import portfolio_lab as pl
from outil import calculs as c
from outil import serveur, travail

LIMITES = ("2012-01-03", "2025-12-30")
DONNEES = Path(serveur.WEB) / "donnees"


# --------------------------------------------------------------------------- #
#  Refus                                                                       #
# --------------------------------------------------------------------------- #
def test_reglages_par_defaut_acceptes():
    r, erreurs = c.valider({}, LIMITES)
    assert erreurs == {} and r == c.Reglages()


@pytest.mark.parametrize("donnees, champ", [
    ({"fin": "2011-01-01"}, "dates"), ({"debut": "2010-01-04"}, "dates"), ({"fin": "2026-06-01"}, "dates"),
    ({"debut": ""}, "dates"), ({"debut": None}, "dates"), ({"debut": "20120103"}, "dates"),
    ({"titres": 5}, "titres"), ({"titres": 40.5}, "titres"), ({"titres": "40"}, "titres"), ({"titres": True}, "titres"),
    ({"titres": 12}, "titres"),                                     # 12 × 10 % = 1,2 : tout revient à 1/N
    ({"titres": 20, "plafond": 0.05}, "titres"),
    ({"fenetre": 252, "frequence": "monthly"}, "fenetre"),          # 167 mois seulement
    ({"fenetre": 5}, "fenetre"), ({"pas": 0}, "pas"), ({"rf": 0.5}, "rf"), ({"rf": None}, "rf"),
    ({"plafond": 0}, "plafond"), ({"frais": -1}, "frais"), ({"frais": float("nan")}, "frais"),
    ({"univers": "x"}, "univers"), ({"risque": ["ewma"]}, "risque"), ({"rendement": "x"}, "rendement"),
    ({"frequence": "hourly"}, "frequence"), ({"inconnu": 1}, "general"), ([], "general"),
])
def test_refus(donnees, champ):
    r, erreurs = c.valider(donnees, LIMITES)
    assert r is None and champ in erreurs and erreurs[champ]


def test_tous_les_titres_ignore_le_nombre_vise():
    assert c.valider({"univers": "tous", "titres": 12}, LIMITES)[1] == {}


# --------------------------------------------------------------------------- #
#  Calcul                                                                      #
# --------------------------------------------------------------------------- #
REGLAGES = c.Reglages(debut="2019-01-01", fin="2025-12-31", titres=20, frequence="weekly", fenetre=52, pas=13,
                      plafond=0.15)


@pytest.fixture(scope="module")
def calcul(prices, constituents):
    suivi = []
    return c.calculer(REGLAGES, prices, constituents, lambda f, t: suivi.append((f, t))), suivi


def test_calcul_identique_au_moteur(calcul, prices, constituents):
    """L'outil n'ajoute aucune formule : mêmes chiffres qu'un appel direct au paquet."""
    res, _ = calcul
    titres = pl.StratifiedBySector(20, seed=c.RANDOM_SEED).select(constituents)
    px = pl.resample_prices(pl.clean_prices(prices[titres].loc["2019-01-01":"2025-12-31"]), "weekly").dropna(how="all")
    cfg = pl.ExperimentConfig(universe=pl.AllUniverse(), frequency="weekly", return_mode="simple",
                              cov_estimator=pl.LedoitWolfCovariance(), mean_estimator=pl.SampleMean(),
                              objective="max_sharpe", optimizer=pl.CVXPYOptimizer(), long_only=True, w_max=0.15,
                              risk_free_annual=0.04)
    direct = pl.run_walk_forward(px, cfg, backtest_config=c.WalkForwardBacktestConfig(
        estimation_window=52, holding_period=13, transaction_cost_bps=10.0, long_only=True, frequency="weekly",
        risk_free_annual=0.04))
    run = res["runs"]["5|0.15|10"]
    assert run["sharpe"] == pytest.approx(direct.metrics["Sharpe"], abs=1e-3)
    assert run["nav"][-1] == pytest.approx(direct.history["strategy_nav"].iloc[-1], abs=1e-3)


def test_calcul_coherent(calcul):
    res, suivi = calcul
    meta = res["meta"]
    assert len(res["runs"]) == 6 and res["runs"]["0|0.15|10"]["test"] is None
    for i in range(6):
        run, w = res["runs"][f"{i}|0.15|10"], res["poids"][f"{i}|0.15"]
        assert len(run["nav"]) == len(run["dd"]) == len(meta["dates"])
        assert min(run["dd"]) * 100 == pytest.approx(run["mdd"], abs=0.02)
        for k in range(len(meta["decisions"])):
            assert sum(s[k] for s in w["sect"]) == pytest.approx(1, abs=0.01)
            assert max(p for _, p in w["top"][k]) <= 0.15 + 1e-3
    assert suivi[-1][0] == suivi[-1][1] == 6 * len(meta["decisions"])  # la barre finit à 100 %
    json.dumps(res, allow_nan=False)


def test_calcul_sans_decision_ou_sans_titres(prices, constituents):
    with pytest.raises(c.AucuneDecision):
        c.calculer(c.replace(REGLAGES, fin="2019-10-01"), prices, constituents)
    tardifs = prices.copy()
    tardifs.iloc[:400, 5:] = float("nan")
    with pytest.raises(c.TropPeuDeTitres, match="5 actions"):
        c.calculer(c.replace(REGLAGES, univers="tous"), tardifs, constituents)


def test_titres_pris_dans_les_cours_enregistres(constituents):
    r = c.Reglages(titres=20)
    assert c.choisir_titres(r, constituents, constituents.index)[1] is False
    titres, restreint = c.choisir_titres(r, constituents, constituents.index[::2])
    assert restreint and set(titres) <= set(constituents.index[::2])


# --------------------------------------------------------------------------- #
#  Processus de calcul et API                                                  #
# --------------------------------------------------------------------------- #
def _finir(reglages, racine, dossier, fait, total):
    fait.value, total.value = 3, 3
    (Path(dossier) / "fin.json").write_text(json.dumps({"etat": "fini", "resultat": {"ok": reglages["titres"]}}))


def _attendre(reglages, racine, dossier, fait, total):
    fait.value, total.value = 1, 10
    time.sleep(60)


def _mourir(reglages, racine, dossier, fait, total):
    raise SystemExit(3)


def _jusqua(atelier, etat, delai=30.0):
    fin = time.monotonic() + delai
    while time.monotonic() < fin:
        e = atelier.etat()
        if e["etat"] == etat:
            return e
        time.sleep(0.05)
    raise AssertionError(f"état attendu {etat!r}, obtenu {atelier.etat()}")


def test_atelier_fini():
    a = travail.Atelier(cible=_finir)
    assert a.etat() == {"etat": "aucun"} and a.resultat() is None
    assert a.lancer(c.Reglages(titres=30))
    assert _jusqua(a, "fini")["reglages"]["titres"] == 30
    assert a.resultat() == {"ok": 30}
    a.annuler()
    assert a.etat() == {"etat": "aucun"}


def test_atelier_un_seul_calcul_et_annulation_reelle():
    a = travail.Atelier(cible=_attendre)
    assert a.lancer(c.Reglages())
    assert not a.lancer(c.Reglages())
    processus, dossier = a._p, Path(a._dossier)
    a.annuler()
    assert not processus.is_alive() and not dossier.exists() and a.etat() == {"etat": "aucun"}


def test_atelier_processus_mort_est_dit():
    a = travail.Atelier(cible=_mourir)
    a.lancer(c.Reglages())
    assert "arrêté" in _jusqua(a, "echec")["raison"]


def test_api(tmp_path, monkeypatch):
    a = travail.Atelier(cible=_attendre)
    code, etat = serveur.repondre(a, "GET", "/api/etat")
    assert code == 200 and (etat["debut"], etat["fin"]) == LIMITES
    assert serveur.repondre(a, "POST", "/api/calcul", b"pas du json")[0] == 400
    code, r = serveur.repondre(a, "POST", "/api/calcul", json.dumps({"titres": 1}).encode())
    assert code == 400 and "titres" in r["erreurs"]
    monkeypatch.setattr(c, "cours_presents", lambda racine: False)
    assert serveur.repondre(a, "POST", "/api/calcul", b"{}") == (409, {"raison": "cours"})
    monkeypatch.setattr(c, "cours_presents", lambda racine: True)
    try:
        assert serveur.repondre(a, "POST", "/api/calcul", b"{}")[0] == 202
        assert serveur.repondre(a, "POST", "/api/calcul", b"{}") == (409, {"raison": "occupe"})
        assert serveur.repondre(a, "GET", "/api/resultat")[0] == 404
        assert serveur.repondre(a, "DELETE", "/api/calcul") == (200, {"etat": "aucun"})
    finally:
        a.annuler()
    assert serveur.repondre(a, "GET", "/api/autre")[0] == 404


@pytest.mark.parametrize("entetes, ecriture, attendu", [
    ({"Host": "127.0.0.1:8600"}, False, True), ({"Host": "localhost:8600"}, False, True),
    ({"Host": "exemple.com"}, False, False), ({}, False, False),
    ({"Host": "127.0.0.1:8600"}, True, False),                                    # sans l'en-tête de l'outil
    ({"Host": "127.0.0.1:8600", "X-Outil": "1"}, True, True),
    ({"Host": "127.0.0.1:8600", "X-Outil": "1", "Origin": "http://127.0.0.1:8600"}, True, True),
    ({"Host": "127.0.0.1:8600", "X-Outil": "1", "Origin": "http://exemple.com"}, True, False),
    ({"Host": "127.0.0.1:8600", "X-Outil": "1", "Origin": "null"}, True, False),
])
def test_seules_nos_pages_peuvent_agir(entetes, ecriture, attendu):
    assert serveur.permis(entetes, ecriture) is attendu


def test_serveur_limite_a_cette_machine():
    s = serveur.creer(0, travail.Atelier(cible=_finir))
    try:
        assert s.server_address[0] == "127.0.0.1"
    finally:
        s.server_close()


# --------------------------------------------------------------------------- #
#  Fichiers fournis                                                            #
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def fournis():
    return json.loads((DONNEES / "resultats.json").read_text(encoding="utf-8"))


def test_fournis_sont_les_chiffres_du_recalcul(fournis):
    """Invariant 7 : à 10 % et 10 pb, les Sharpe sont ceux de la table publiée (univers Σ, « après »)."""
    table = (c.RACINE / "docs/recalculs/recalcul_readme__yfinance_2026-12-23.md").read_text(encoding="utf-8")
    bloc = table.split("### Stratégies, univers Σ")[1].split("###")[0]
    noms = ("1/N", "Variance minimale", "Parité de risque", "Diversification max", "Mean-Variance (max_utility)",
            "Max Sharpe")
    for i, nom in enumerate(noms):
        ligne = next(x for x in bloc.splitlines() if x.startswith(f"| {nom} |"))
        assert fournis["runs"][f"{i}|0.1|10"]["sharpe"] == pytest.approx(float(ligne.split("|")[3]), abs=6e-4)
    assert fournis["meta"]["sha"] == c.manifeste().sha256


def test_fournis_complets_et_sans_cours(fournis):
    meta = fournis["meta"]
    assert len(fournis["runs"]) == 6 * 9 and len(fournis["poids"]) == 6 * 3
    assert meta["dates"][-1] == meta["fin"] and meta["tests"]["nombre"] == 45
    # Seules des séries de portefeuille : aucune clé ne porte le nom d'un titre.
    assert set(next(iter(fournis["runs"].values()))) == {"nav", "dd", "cagr", "vol", "sharpe", "mdd", "rot", "replis", "test"}
    assert all(run["nav"][0] == pytest.approx(1, abs=0.1) for run in fournis["runs"].values())


def test_analyses_fournies():
    a = json.loads((DONNEES / "analyses.json").read_text(encoding="utf-8"))
    ecarts = {k: (round(v["gap"], 3), round(v["mde"], 3)) for k, v in a["conclure"]["paires"].items()}
    assert ecarts == {"1|0": (-0.001, 0.09), "2|0": (-0.03, 0.291), "2|1": (-0.028, 0.207)}
    cr = a["crises"]
    assert len(cr["simulation"]) == len(cr["portefeuilles"]) * len(cr["horizons"]) * len(cr["blocs"])
    assert len(cr["chocs"]) == len(cr["portefeuilles"]) * len(cr["vols"]) * len(cr["corrs"])


def test_pages_sans_ressource_exterieure():
    """L'outil marche hors ligne : aucune adresse extérieure dans les pages, polices et licences comprises."""
    for f in [*serveur.WEB.glob("*.html"), *serveur.WEB.glob("*.css"), *(serveur.WEB / "js").glob("*.js")]:
        adresses = re.findall(r"https?://[^\s\"')]+", f.read_text(encoding="utf-8"))
        assert [u for u in adresses if not u.startswith("http://www.w3.org/")] == [], f.name
    assert (serveur.WEB / "polices" / "YsabeauOffice-OFL.txt").is_file()


def test_memes_bornes_en_python_et_dans_la_page():
    page = (serveur.WEB / "index.html").read_text(encoding="utf-8")
    for nom, choix in (("univers", c.UNIVERS), ("frequence", c.PERIODES), ("rendement", c.RENDEMENTS), ("risque", c.RISQUES)):
        bloc = page.split(f'<select name="{nom}">')[1].split("</select>")[0]
        assert re.findall(r'value="([^"]+)"', bloc) == list(choix)


def test_dates_fournies_sont_des_seances(fournis):
    jours = pd.to_datetime(fournis["meta"]["dates"])
    assert jours.is_monotonic_increasing and (jours.dayofweek < 5).all()
