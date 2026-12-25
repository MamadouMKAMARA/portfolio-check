"""Serveur local : les pages de `outil/web/` et une petite API de calcul.

Bibliothèque standard seulement. N'écoute que cette machine. Une page web ouverte ailleurs dans le
navigateur ne peut pas lancer de calcul : l'hôte, l'origine et un en-tête propre à l'outil sont vérifiés.
"""
from __future__ import annotations

import json
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from outil import calculs as c
from outil.travail import Atelier

WEB = Path(__file__).resolve().parent / "web"
HOTES = ("127.0.0.1", "localhost")
TAILLE_MAX = 4096
SECURITE = {
    "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
                               "base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer"}


def permis(entetes, ecriture: bool) -> bool:
    """Requête venue de cette machine et, pour agir, de nos propres pages."""
    hote = (entetes.get("Host") or "").rsplit(":", 1)[0]
    if hote not in HOTES:
        return False
    origine = entetes.get("Origin")
    if origine and urlsplit(origine).netloc != entetes.get("Host"):
        return False
    return not ecriture or entetes.get("X-Outil") == "1"


def repondre(atelier: Atelier, methode: str, chemin: str, corps: bytes = b"") -> tuple[int, dict]:
    """L'API, sans réseau : `(code, réponse)`."""
    if (methode, chemin) == ("GET", "/api/etat"):
        m = c.manifeste(atelier.racine)
        return 200, {"cours": c.cours_presents(atelier.racine), "debut": m.start, "fin": m.end,
                     "calcul": atelier.etat()}
    if chemin == "/api/calcul" and methode == "GET":
        return 200, atelier.etat()
    if chemin == "/api/calcul" and methode == "DELETE":
        atelier.annuler()
        return 200, atelier.etat()
    if (methode, chemin) == ("GET", "/api/resultat"):
        res = atelier.resultat()
        return (200, res) if res else (404, {"raison": "Aucun résultat prêt."})
    if chemin == "/api/calcul" and methode == "POST":
        try:
            donnees = json.loads(corps)
        except ValueError:
            return 400, {"erreurs": {"general": "Réglages illisibles."}}
        m = c.manifeste(atelier.racine)
        reglages, erreurs = c.valider(donnees, (m.start, m.end))
        if erreurs:
            return 400, {"erreurs": erreurs}
        if not c.cours_presents(atelier.racine):
            return 409, {"raison": "cours"}
        return (202, atelier.etat()) if atelier.lancer(reglages) else (409, {"raison": "occupe"})
    return 404, {"raison": "Adresse inconnue."}


class Pages(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript",
                      ".woff2": "font/woff2", ".json": "application/json"}

    def __init__(self, *args, atelier: Atelier, **kwargs):
        self.atelier = atelier
        super().__init__(*args, directory=str(WEB), **kwargs)

    def _api(self) -> None:
        chemin = urlsplit(self.path).path
        if not permis(self.headers, self.command != "GET"):
            return self._json(403, {"raison": "Requête refusée."})
        try:
            taille = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            taille = -1
        if not 0 <= taille <= TAILLE_MAX:
            self.close_connection = True
            return self._json(413, {"raison": "Requête trop longue."})
        corps = self.rfile.read(taille) if taille else b""
        self._json(*repondre(self.atelier, self.command, chemin, corps))

    def _json(self, code: int, donnees: dict) -> None:
        corps = json.dumps(donnees, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(corps)))
        self.end_headers()
        self.wfile.write(corps)

    def do_GET(self) -> None:
        self._api() if self.path.startswith("/api/") else super().do_GET()

    do_POST = do_DELETE = _api

    def list_directory(self, path):
        self.send_error(404)

    def end_headers(self) -> None:
        for k, v in SECURITE.items():
            self.send_header(k, v)
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_request(self, code="-", size="-") -> None:
        if not str(code).startswith(("2", "3")):
            super().log_request(code, size)


def creer(port: int, atelier: Atelier | None = None) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), partial(Pages, atelier=atelier or Atelier()))
