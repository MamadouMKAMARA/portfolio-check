"""`scripts/etude_sigma_french.py` sur petits panneaux simulés, hors ligne (aucune donnée de French)."""
from __future__ import annotations

import json
import sys
import warnings
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import etude_sigma_french as etude  # noqa: E402

from portfolio_lab.walk_forward import iter_windows  # noqa: E402

PETIT = etude.Reglages(n49=6, n30=4, tirages=200)


def panneau(jours: int, n: int, *, graine: int = 0, fin: str = "2026-10-30") -> pd.DataFrame:
    """Rendements simulés : un facteur commun et des volatilités différentes."""
    rng = np.random.default_rng(graine)
    vols = np.linspace(0.006, 0.015, n)
    x = 0.6 * rng.standard_normal((jours, 1)) + 0.8 * rng.standard_normal((jours, n))
    index = pd.bdate_range(end=fin, periods=jours, name="date")
    return pd.DataFrame(x * vols, index=index, columns=[f"S{i}" for i in range(n)])


# --------------------------------------------------------------------------- #
#  Parseur                                                                     #
# --------------------------------------------------------------------------- #
def table_texte(etiquette: str, df: pd.DataFrame) -> str:
    lignes = [f"  {etiquette} ", "," + ",".join(f" {c}  " for c in df.columns)]
    for date, ligne in df.iterrows():
        valeurs = ", ".join("-99.99" if np.isnan(v) else f"{100 * v:9.4f}" for v in ligne)
        lignes.append(f"{date:%Y%m%d}, {valeurs}")
    return "\n".join(lignes) + "\n"


def fichier_french(vw: pd.DataFrame) -> str:
    return ("This file was created by a simulation.\nMissing data are -99.99 or -999.\n\n"
            + table_texte("Average Value Weighted Returns -- Daily", vw) + "\n\n"
            + table_texte("Average  Equal Weighted Returns -- Daily", vw * 0 + 0.5)
            + "\n  Copyright 2026 Personne\n")


def ecrire_zip(chemin: Path, texte: str) -> Path:
    with zipfile.ZipFile(chemin, "w") as archive:
        archive.writestr("Simule_Daily.csv", texte)
    return chemin


def test_parseur_table_ponderee_codes_manquants_et_espaces(tmp_path):
    vw = panneau(5, 3)
    texte = fichier_french(vw)
    premiere = next(x for x in texte.splitlines() if x.startswith(f"{vw.index[0]:%Y%m%d}"))
    champs = premiere.split(",")
    champs[1], champs[2] = " -99.99", "-999"
    lu, sha = etude.lire_zip(ecrire_zip(tmp_path / "a.zip", texte.replace(premiere, ",".join(champs), 1)), 3)
    assert list(lu.columns) == ["S0", "S1", "S2"] and len(sha) == 64 and len(lu) == 5
    assert lu.iloc[0, :2].isna().all()
    np.testing.assert_allclose(lu.to_numpy()[1:], vw.to_numpy()[1:], atol=1e-6)
    assert np.abs(lu.to_numpy()[1:]).max() < 0.1  # la table équipondérée (50 %) n'est pas prise


def test_parseur_refus():
    vw = panneau(5, 3)
    bon = fichier_french(vw)
    seule_ew = table_texte("Average Equal Weighted Returns -- Daily", vw)
    for texte, n, message in [
        (seule_ew, 3, "0 fois"), (bon, 4, "colonnes"),
        (bon + table_texte("Average Value Weighted Returns -- Daily", vw), 3, "2 fois"),
        (table_texte("Average Value Weighted Returns -- Daily", vw.iloc[[0, 1, 1]]), 3, "doublon"),
        (table_texte("Average Value Weighted Returns -- Daily", vw.iloc[[1, 0]]), 3, "non triées"),
    ]:
        with pytest.raises(ValueError, match=message):
            etude.lire_table(texte, n)


# --------------------------------------------------------------------------- #
#  Début de P et de S2                                                         #
# --------------------------------------------------------------------------- #
def test_debuts_de_p_et_s2():
    r49, r30 = panneau(1000, 6, fin="2026-11-13"), panneau(1000, 4, graine=1, fin="2026-11-13")
    r49.iloc[:500, 2] = np.nan
    r30.iloc[:10, 0] = np.nan
    regl = replace(PETIT, debut_max="2027-01-01")
    p, s2 = etude.panneaux(r49, r30, regl)
    assert p.index[0] == r49.index[500] and p.index[-1] == pd.Timestamp("2026-10-30")
    assert s2.index[0] == r30.index[10] and s2.index[-1] == r49.index[499]
    with pytest.raises(ValueError, match="après la limite"):
        etude.panneaux(r49, r30, PETIT)
    troue = r49.copy()
    troue.iloc[600, 1] = np.nan  # P repart juste après ; S2 s'arrête la veille
    p, s2 = etude.panneaux(troue, r30, regl)
    assert p.index[0] == r49.index[601] and s2.index[-1] == r49.index[600]
    with pytest.raises(ValueError, match="après la limite"):
        etude.panneaux(troue, r30, replace(PETIT, debut_max=str(r49.index[550].date())))
    troue.iloc[-11, 1] = np.nan  # dernière séance avant la fin (31/10) : 10 séances de novembre
    assert troue.index[-11] == pd.Timestamp(regl.fin) - pd.offsets.BDay()
    with pytest.raises(ValueError, match="P : dernière date incomplète"):
        etude.panneaux(troue, r30, regl)
    troue30 = r30.copy()
    troue30.iloc[300, 1] = np.nan
    with pytest.raises(ValueError, match="S2 : valeur manquante"):
        etude.panneaux(r49, troue30, regl)


# --------------------------------------------------------------------------- #
#  Anti-fuite et « une seule chose change »                                    #
# --------------------------------------------------------------------------- #
def fuite(rendements, window, step, *, min_test_len):
    """Fuite exprès : la fenêtre d'estimation inclut le premier jour détenu."""
    for date, _, test in iter_windows(rendements, window, step, min_test_len=min_test_len):
        pos = rendements.index.get_loc(date)
        yield date, rendements.iloc[pos - window + 1:pos + 1], test


@pytest.mark.parametrize("nom", list(etude.ESTIMATEURS))
def test_anti_fuite(nom):
    r = panneau(252 + 21 * 6, 6)
    k = 3  # décision au milieu de l'échantillon
    modifie = r.copy()
    pos = 252 + 21 * k
    chocs = np.random.default_rng(9).normal(0, 0.05, modifie.iloc[pos:].shape)
    modifie.iloc[pos:] += np.clip(chocs, -0.3, 0.3)

    def poids(x, fenetres):
        return etude.calculer_serie(x, "P", nom, True, PETIT, fenetres=fenetres)["poids"]

    avant, apres = poids(r, iter_windows), poids(modifie, iter_windows)
    np.testing.assert_array_equal(avant[:k + 1], apres[:k + 1])
    assert not np.array_equal(avant[k + 1:], apres[k + 1:])
    assert not np.array_equal(poids(r, fuite)[:k + 1], poids(modifie, fuite)[:k + 1])


def test_seul_l_estimateur_change(monkeypatch):
    recus, appels = {}, []
    for nom, estimateur in etude.ESTIMATEURS.items():
        def estimer(train, nom=nom, reel=estimateur.estimate):
            recus.setdefault(nom, []).append(train.copy())
            return reel(train)
        monkeypatch.setattr(estimateur, "estimate", estimer)
    reel_solve = etude.CVXPYOptimizer.solve

    def solve(self, mu, sigma, **kw):
        appels.append((tuple(mu), tuple(sorted(kw.items()))))
        return reel_solve(self, mu, sigma, **kw)
    monkeypatch.setattr(etude.CVXPYOptimizer, "solve", solve)

    r = panneau(252 + 21 * 3, 4)
    series = {nom: etude.calculer_serie(r, "P", nom, True, PETIT) for nom in etude.ESTIMATEURS}
    assert len(etude.ESTIMATEURS) == 8 and len(appels) == 8 * 3 and len(set(appels)) == 1
    for nom, serie in series.items():
        assert list(serie["dates"]) == list(r.index[[252, 273, 294]])
        for a, b in zip(recus[nom], recus[etude.REFERENCE], strict=True):
            pd.testing.assert_frame_equal(a, b)


# --------------------------------------------------------------------------- #
#  Dérive et rotation                                                          #
# --------------------------------------------------------------------------- #
def test_derive_et_rotation_a_la_main(monkeypatch):
    test = np.array([[0.1, -0.1], [0.0, 0.2]])
    rend, fin = etude.detenir(test, np.array([0.6, 0.4]))
    np.testing.assert_allclose(rend, [0.02, 1.092 / 1.02 - 1])
    np.testing.assert_allclose(fin, [0.66 / 1.092, 0.432 / 1.092])
    rend, fin = etude.detenir(test, np.array([1.5, -0.5]))
    np.testing.assert_allclose(rend, [0.2, 1.11 / 1.2 - 1])
    np.testing.assert_allclose(fin, [1.65 / 1.11, -0.54 / 1.11])

    r = panneau(6, 2)

    def deux_periodes(rendements, window, step, *, min_test_len):
        for debut in (2, 4):
            bloc = pd.DataFrame(test, index=r.index[debut:debut + 2], columns=r.columns)
            yield r.index[debut], r.iloc[:2], bloc

    cibles = iter([np.array([1.5, -0.5]), np.array([0.5, 0.5])])
    monkeypatch.setattr(etude, "resoudre", lambda sigma, long_only: (next(cibles), 0.0, False))
    s = etude.calculer_serie(r, "S1", etude.REFERENCE, False, PETIT, fenetres=deux_periodes)
    attendu = abs(0.5 - 1.65 / 1.11) + abs(0.5 + 0.54 / 1.11)
    assert np.isnan(s["rot"][0]) and s["rot"][1] == pytest.approx(attendu)
    assert etude.rotation(s["rot"]) == pytest.approx(attendu * 1200)
    assert s["rot_moteur"][1] == pytest.approx(2.0)  # Σ|w − w_précédent|
    np.testing.assert_allclose(s["rend_moteur"][0], test @ [1.5, -0.5])


# --------------------------------------------------------------------------- #
#  Bootstrap et verdicts                                                       #
# --------------------------------------------------------------------------- #
def serie_iid(graine: int, k: int = 400, vol: float = 0.01) -> dict:
    rng = np.random.default_rng(graine)
    rot = rng.uniform(0, 0.5, k)
    rot[0] = np.nan
    return {"rend": rng.normal(0, vol, (k, 21)), "rot": rot}


def test_bootstrap_et_proche_des_formules_fermees():
    series = {etude.REFERENCE: serie_iid(1), "B": serie_iid(2, vol=0.012)}
    res = etude.bootstrap(series, 1, replace(PETIT, tirages=4000))
    ecart_rot = series["B"]["rot"] - series[etude.REFERENCE]["rot"]
    attendu = np.nanstd(ecart_rot) / np.sqrt(399) * 1200
    assert res["rotation"]["B"]["et"] == pytest.approx(attendu, rel=0.05)
    v = [etude.volatilite(s["rend"]) for s in series.values()]
    assert res["volatilite"]["B"]["ecart"] == pytest.approx(v[1] - v[0])
    assert res["volatilite"]["B"]["et"] == pytest.approx(np.hypot(*v) / np.sqrt(2 * 8400), rel=0.06)
    assert res["rotation"]["B"]["detectable_individuel"] == pytest.approx(2.8 * res["rotation"]["B"]["et"])


def test_bootstrap_blocs_entiers_apparies_et_deterministe():
    effectifs = np.vstack(list(etude.tirages_blocs(12, 3, 50, 42)))
    debuts = np.random.default_rng(42).integers(0, 12, size=(50, 4))
    for ligne, d in zip(effectifs, debuts):
        attendu = np.bincount([(x + j) % 12 for x in d for j in range(3)], minlength=12)
        np.testing.assert_array_equal(ligne, attendu)
    np.testing.assert_array_equal(effectifs, np.vstack(list(etude.tirages_blocs(12, 3, 50, 42, lot=7))))
    a = serie_iid(1, 60)
    decale = {"rend": a["rend"], "rot": a["rot"] + 0.1}
    series = {etude.REFERENCE: a, "B": decale, "C": serie_iid(3, 60)}
    res = etude.bootstrap(series, 6, PETIT)
    assert res["rotation"]["B"]["et"] == 0.0  # mêmes tirages : l'écart constant ne varie pas
    assert res["rotation"]["B"]["exclut_zero"]
    assert res == etude.bootstrap(series, 6, PETIT)


def test_estimateurs_identiques():
    a = serie_iid(1, 60)
    res = etude.bootstrap({etude.REFERENCE: a, "B": dict(a), "C": serie_iid(3, 60)}, 6, PETIT)
    for cle in ("volatilite", "rotation"):
        b = res[cle]["B"]
        assert (b["ecart"], b["et"], b["individuel"], b["corrige"]) == (0.0, 0.0, [0.0, 0.0], [0.0, 0.0])
        assert np.isfinite(res[cle]["C"]["corrige"]).all()
    assert not res["rotation"]["B"]["exclut_zero"]


@pytest.mark.parametrize("bas, haut, attendu", [
    (0.6, 0.9, "important (plus volatil)"), (-0.9, -0.6, "important (moins volatil)"),
    (-0.2, 0.3, "négligeable"), (-0.5, 0.5, "négligeable"), (0.1, 0.5, "négligeable"),
    (-0.6, 0.6, etude.NON_CONCLUANT), (-0.2, 0.9, etude.NON_CONCLUANT),
    (0.5, 0.9, f"{etude.NON_CONCLUANT} ; {etude.SENS}"),
    (-0.9, -0.5, f"{etude.NON_CONCLUANT} ; {etude.SENS}"),
])
def test_verdicts(bas, haut, attendu):
    assert etude.verdict_volatilite(bas, haut) == attendu


def test_reponse_globale():
    imp, neg = "important (plus volatil)", "négligeable"
    assert etude.reponse_globale({"a": neg, "b": imp}) == ("oui", ["b"])
    assert etude.reponse_globale({"a": neg, "b": neg}) == ("non, à ce seuil", [])
    assert etude.reponse_globale({"a": neg, "b": etude.NON_CONCLUANT}) == (etude.NON_CONCLUANT, [])


# --------------------------------------------------------------------------- #
#  Solveur                                                                     #
# --------------------------------------------------------------------------- #
def _inexact(*args, **kwargs):
    warnings.warn("Solution may be inaccurate.", UserWarning)
    return np.full(4, 0.25)


def _plante(*args, **kwargs):
    raise ArithmeticError("solveur en panne")


@pytest.mark.parametrize("faux", [lambda *a, **k: None, _inexact, _plante,
                                  lambda *a, **k: np.full(4, 0.25)])  # non optimal
def test_echec_du_solveur(monkeypatch, faux):
    monkeypatch.setattr(etude.CVXPYOptimizer, "solve", faux)
    r = panneau(252 + 42, 4)
    with pytest.raises(RuntimeError, match=rf"essai P, estimateur OAS, {r.index[252].date()}"):
        etude.calculer_serie(r, "P", "OAS", True, PETIT)


def slsqp(sigma: np.ndarray, bas: float) -> np.ndarray:
    s = sigma / np.mean(np.diag(sigma))
    n = len(s)
    res = minimize(lambda w: w @ s @ w, np.full(n, 1 / n), jac=lambda w: 2 * s @ w, method="SLSQP",
                   bounds=[(bas, 1.0)] * n, options={"ftol": 1e-14, "maxiter": 1000},
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
    assert res.success
    return res.x


def test_poids_contre_resolutions_independantes():
    sigma = panneau(252, 6).cov().to_numpy() * 252
    w, exces, borne = etude.resoudre(sigma, True)
    np.testing.assert_allclose(w, slsqp(sigma, 0.0), atol=1e-5)
    assert w.min() >= 0 and w.sum() == pytest.approx(1) and exces < 1e-3 and not borne
    w, exces, borne = etude.resoudre(sigma, False)
    inverse = np.linalg.solve(sigma, np.ones(6))
    np.testing.assert_allclose(w, inverse / inverse.sum(), atol=1e-5)
    assert abs(exces) < 1e-3 and not borne
    # Deux actifs presque identiques : la forme fermée sort des bornes.
    lie = np.array([[0.04, 0.0435, 0.0], [0.0435, 0.049, 0.0], [0.0, 0.0, 0.09]])
    w, exces, borne = etude.resoudre(lie, False)
    np.testing.assert_allclose(w, slsqp(lie, -1.0), atol=1e-4)
    assert borne and np.isnan(exces)


def test_arret_apres_la_duree_maximale():
    with pytest.raises(RuntimeError, match="au-delà"):
        etude.calculer_serie(panneau(300, 4), "P", "OAS", True, PETIT, echeance=0.0)


# --------------------------------------------------------------------------- #
#  Bout en bout                                                                #
# --------------------------------------------------------------------------- #
def plus_longue_liste(x) -> int:
    if isinstance(x, dict):
        return max((plus_longue_liste(v) for v in x.values()), default=0)
    if isinstance(x, list):
        return max([len(x), *map(plus_longue_liste, x)])
    return 0


def test_bout_en_bout(tmp_path, capsys):
    r49 = panneau(900, 6, fin="2026-11-13")
    r49.iloc[:400, 0] = np.nan
    r30 = panneau(900, 4, graine=1, fin="2026-11-13")
    z49 = ecrire_zip(tmp_path / "z49.zip", fichier_french(r49))
    z30 = ecrire_zip(tmp_path / "z30.zip", fichier_french(r30))
    regl = replace(PETIT, debut_max="2027-01-01", coupure_d=str(r49.index[400 + 252 + 105].date()))
    racine = tmp_path / "depot"
    base = ["calculer", "--date", "2026-12-24", "--racine", str(racine)]

    assert etude.main(["importer", "--zip49", str(z49), "--zip30", str(z30), "--date",
                       "2026-12-24", "--racine", str(racine)], regl) == 0
    sortie = capsys.readouterr().out
    assert f"Début de P : {r49.index[400].date()}" in sortie and "olatilité" not in sortie
    assert etude.main([*base, "--sortie", str(tmp_path / "a")], regl) == 0
    texte = (tmp_path / "a" / "resultats.json").read_bytes()
    reference = str(tmp_path / "a" / "resultats.json")
    capsys.readouterr()
    assert etude.main([*base, "--sortie", str(tmp_path / "b"), "--jobs", "2",
                       "--comparer", reference], regl) == 0
    assert "identiques" in capsys.readouterr().out
    assert (tmp_path / "b" / "resultats.json").read_bytes() == texte

    res = json.loads(texte)
    assert set(res["essais"]) == {"P", "S1", "S2", "D_avant", "D_depuis"}
    assert res["essais"]["D_avant"]["fenetres"] == 5
    assert res["essais"]["D_avant"]["fenetres"] + res["essais"]["D_depuis"]["fenetres"] \
        == res["essais"]["P"]["fenetres"]
    # D : la première période de la seconde moitié garde sa rotation (seul l'achat initial est exclu).
    p_, d1, d2 = (res["essais"][e] for e in ("P", "D_avant", "D_depuis"))
    for nom in etude.ESTIMATEURS:
        rot = [e["estimateurs"][nom]["rotation"] for e in (p_, d1, d2)]
        somme = rot[1] * (d1["fenetres"] - 1) + rot[2] * d2["fenetres"]
        assert rot[0] * (p_["fenetres"] - 1) == pytest.approx(somme, abs=1e-4)
    assert res["essais"]["P"]["fin_donnees"] == "2026-10-30"
    assert set(res["conclusion"]["verdicts"]) == set(etude.COMPARES)
    assert plus_longue_liste(res) <= 7  # aucune série quotidienne ni par période
    assert str(tmp_path).encode() not in texte
    assert "Réponse" in (tmp_path / "a" / "tableaux.md").read_text(encoding="utf-8")

    res["essais"]["S1"]["estimateurs"]["OAS"]["volatilite"] += 0.001
    altere = tmp_path / "altere.json"
    altere.write_text(json.dumps(res), encoding="utf-8")
    assert etude.main([*base, "--sortie", str(tmp_path / "c"), "--comparer", str(altere)], regl) == 1
    assert "essais.S1.estimateurs.OAS.volatilite" in capsys.readouterr().out
    assert etude.main([*base, "--sortie", str(tmp_path / "a"), "--comparer", reference], regl) == 2
    assert "écrasé" in capsys.readouterr().err
    assert (tmp_path / "a" / "resultats.json").read_bytes() == texte

    assert etude.main(["calculer", "--zip49", str(z49), "--zip30", str(z30), "--autre-version",
                       "--sortie", str(tmp_path / "d")], regl) == 0
    assert "peuvent différer" in capsys.readouterr().out
    autre = json.loads((tmp_path / "d" / "resultats.json").read_text(encoding="utf-8"))
    assert autre["version"] == "autre-version"
    assert autre["essais"]["P"]["fenetres"] == json.loads(texte)["essais"]["P"]["fenetres"]

    parquet = racine / "data_cache" / "french49_2026-12-24.parquet"
    frame = pd.read_parquet(parquet)
    frame.iloc[-1, 1] += 1e-6
    frame.to_parquet(parquet)
    assert etude.main([*base, "--sortie", str(tmp_path / "e")], regl) == 2
    assert "empreinte" in capsys.readouterr().err
    assert not (tmp_path / "e").exists()
