"""Liste les liens relatifs morts de la documentation versionnée.

Usage, depuis la racine du dépôt : python scripts/verifier_liens.py (code de sortie 1 s'il y en a)
"""
import pathlib
import re
import subprocess

LIEN = re.compile(r"\]\(([^)\s]+)\)")


def main() -> int:
    """Une cible doit être suivie par git : un fichier présent mais non versionné compte comme mort."""
    racine = pathlib.Path(__file__).resolve().parents[1]
    suivis = {racine / f for f in subprocess.check_output(
        ["git", "ls-files", "-z"], cwd=racine, text=True).split("\0") if f}
    dossiers = {p for f in suivis for p in f.parents}
    morts = []
    for doc in sorted(f for f in suivis if f.suffix == ".md" and f.exists()):
        for cible in LIEN.findall(doc.read_text(encoding="utf-8")):
            if re.match(r"(https?:|mailto:|#)", cible):
                continue
            chemin = (doc.parent / cible.split("#")[0]).resolve()
            if chemin not in suivis and chemin not in dossiers:
                morts.append(f"{doc.relative_to(racine)} : {cible}")
    print("\n".join(morts) or "aucun lien mort")
    return int(bool(morts))


if __name__ == "__main__":
    raise SystemExit(main())
