"""`python -m outil` : ouvre l'outil dans le navigateur."""
from __future__ import annotations

import argparse
import os
import webbrowser

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")


def main() -> None:
    from outil import calculs, serveur
    from outil.travail import Atelier

    a = argparse.ArgumentParser(prog="python -m outil", description="Ouvre Portfolio Check sur cette machine.")
    a.add_argument("--port", type=int, default=8600)
    a.add_argument("--sans-navigateur", action="store_true", help="ne pas ouvrir le navigateur")
    args = a.parse_args()
    atelier = Atelier()
    try:
        s = serveur.creer(args.port, atelier)
    except OSError as e:
        raise SystemExit(f"Port {args.port} indisponible ({e.strerror}). Essayer : python -m outil --port 8601")
    adresse = f"http://127.0.0.1:{s.server_address[1]}/"
    print(f"Portfolio Check : {adresse}   (Ctrl+C pour arrêter)")
    if not calculs.cours_presents():
        print("Cours absents : résultats fournis seulement, sans calcul personnalisé.")
    if not args.sans_navigateur:
        webbrowser.open(adresse)
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        atelier.annuler()
        s.server_close()


if __name__ == "__main__":
    main()
