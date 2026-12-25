"""Un calcul à la fois, dans un processus à part : l'avancement se lit, l'annulation est immédiate."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import shutil
import tempfile
import threading
import traceback
from pathlib import Path

from outil import calculs as c

CTX = mp.get_context("spawn")


def _executer(donnees: dict, racine: str, dossier: str, fait, total) -> None:
    """Dans le processus fils. Écrit `fin.json`, d'un seul coup, quand tout est terminé."""
    def avancer(f, t):
        fait.value, total.value = f, t

    try:
        r = c.Reglages(**donnees)
        res = c.calculer(r, *c.charger(Path(racine)), avancer)
        p = [v["test"]["p_value"] for v in res["runs"].values() if v["test"]]
        res["meta"].update(plafonds=[r.plafond], frais=[r.frais], origine="personnalise", snapshot=c.SNAPSHOT,
                           sha=c.manifeste(Path(racine)).sha256,
                           tests={"nombre": len(p), "p_min": min(p, default=None),
                                  "concluants": sum(v < 0.05 for v in p)})
        fin = {"etat": "fini", "resultat": res}
    except c.AucuneDecision:
        fin = {"etat": "vide"}
    except c.TropPeuDeTitres as e:
        fin = {"etat": "echec", "raison": str(e)}
    except Exception as e:  # frontière du processus : la cause complète part au terminal
        traceback.print_exc()
        fin = {"etat": "echec", "raison": f"{type(e).__name__} : {e}"[:300]}
    tmp = Path(dossier) / "fin.tmp"
    tmp.write_text(json.dumps(fin, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, Path(dossier) / "fin.json")


class Atelier:
    """Lance, suit et annule le calcul en cours. Utilisable depuis plusieurs fils."""

    def __init__(self, racine: Path = c.RACINE, cible=_executer):
        self.racine, self.cible = racine, cible
        self._verrou = threading.Lock()
        self._p = self._dossier = self._fin = self._reglages = None
        self._fait, self._total = CTX.Value("i", 0), CTX.Value("i", 0)

    def lancer(self, reglages: c.Reglages) -> bool:
        """Faux si un calcul tourne déjà."""
        with self._verrou:
            if self._etat()["etat"] == "en_cours":
                return False
            self._ranger()
            self._fin, self._reglages = None, c.asdict(reglages)
            self._fait.value = self._total.value = 0
            self._dossier = tempfile.mkdtemp(prefix="portfolio_lab_")
            self._p = CTX.Process(target=self.cible, daemon=True, args=(
                self._reglages, str(self.racine), self._dossier, self._fait, self._total))
            self._p.start()
            return True

    def etat(self) -> dict:
        with self._verrou:
            return self._etat()

    def _etat(self) -> dict:
        if self._p is None and self._fin is None:
            return {"etat": "aucun"}
        if self._fin is None:
            chemin = Path(self._dossier) / "fin.json"
            vivant = self._p.is_alive()  # avant la lecture : sinon une fin écrite entre les deux se perdrait
            if chemin.exists():
                self._fin = json.loads(chemin.read_text(encoding="utf-8"))
                self._ranger()
            elif vivant:
                return {"etat": "en_cours", "fait": self._fait.value, "total": self._total.value,
                        "reglages": self._reglages}
            else:
                self._fin = {"etat": "echec", "raison": "Le calcul s’est arrêté sans réponse."}
                self._ranger()
        return {k: v for k, v in self._fin.items() if k != "resultat"} | {"reglages": self._reglages}

    def resultat(self) -> dict | None:
        with self._verrou:
            self._etat()
            return (self._fin or {}).get("resultat")

    def annuler(self) -> None:
        with self._verrou:
            self._ranger()
            self._fin = None

    def _ranger(self) -> None:
        if self._p is not None:
            if self._p.is_alive():
                self._p.terminate()
            self._p.join(5)
            if self._p.is_alive():
                self._p.kill()
        if self._dossier:
            shutil.rmtree(self._dossier, ignore_errors=True)
        self._p = self._dossier = None
