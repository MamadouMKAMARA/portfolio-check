"""Figure de l'étude Σ sur les données de French, à partir de ``resultats.json``.

    python scripts/figure_sigma_french.py

Écrit ``figure.svg`` à côté du JSON ; deux lancements donnent le même fichier.
"""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

DOSSIER = Path(__file__).resolve().parents[1] / "docs/etudes/sigma_french_resultats"
ENCRE, DISCRET, GRIS = "#0b0b0b", "#52514e", "#8a8984"
TEINTES = {"négligeable": "#2a78d6", "on ne peut pas conclure": "#eb6834"}


def nombre(x, decimales=0):
    """Nombre au format français : virgule, signe moins, espace des milliers."""
    texte = f"{x:,.{decimales}f}".replace(",", "\u00a0").replace(".", ",")
    return texte.replace("-", "−")


def figure():
    """Construit la figure à deux panneaux."""
    essai = json.loads((DOSSIER / "resultats.json").read_text(encoding="utf-8"))["essais"]["P"]
    ecarts = essai["comparaisons"]["bloc_6"]["volatilite"]
    noms = sorted(ecarts, key=lambda n: ecarts[n]["ecart"], reverse=True)
    rotations = [essai["estimateurs"][n]["rotation"] for n in noms]
    repere = essai["estimateurs"]["Empirique"]["rotation"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": ENCRE,
                         "xtick.color": DISCRET, "svg.hashsalt": "sigma_french"})
    fig, (g, d) = plt.subplots(1, 2, sharey=True, figsize=(600 / 72, 4.6), facecolor="white")
    fig.subplots_adjust(left=0.17, right=0.98, top=0.87, bottom=0.21, wspace=0.08)

    g.axvspan(-0.5, 0.5, color="#efeeea", lw=0, zorder=0)
    g.axvline(0, color=GRIS, lw=0.8, zorder=1)
    for y, nom in enumerate(noms):
        e = ecarts[nom]
        verdict = list(TEINTES)[0 if e["verdict"].startswith("négligeable") else 1]
        g.plot(e["corrige"], [y, y], color=TEINTES[verdict], lw=2, solid_capstyle="round")
        g.plot(e["ecart"], y, "o", color=TEINTES[verdict], ms=7, mec="white", mew=1)
    g.text(-0.25, -0.95, "écart négligeable", ha="center", va="center", color=DISCRET,
           fontsize=8.5)
    g.set_xlim(-0.6, 0.85)
    g.set_xticks([-0.5, -0.25, 0, 0.25, 0.5, 0.75])
    g.xaxis.set_major_formatter(FuncFormatter(
        lambda x, _: "0" if x == 0 else nombre(x, 2).rstrip("0")))
    # « λ=0.94 » devient « λ=0,94 » ; le point de « Corr. » reste.
    g.set_yticks(range(len(noms)), [re.sub(r"(\d)\.(\d)", r"\1,\2", n) for n in noms])
    g.set_ylim(len(noms) - 0.4, -1.4)

    d.barh(range(len(noms)), rotations, height=0.55, color=GRIS, zorder=2)
    d.axvline(repere, color=ENCRE, lw=1, ls=(0, (4, 2)), zorder=3)
    d.text(repere + 20, -0.95, f"Empirique : {nombre(repere)}\u00a0%", va="center")
    for y, valeur in enumerate(rotations):
        # Jamais sur le trait repère : les barres proches sont étiquetées après lui.
        d.text(max(valeur, repere) + 20, y, f"{nombre(valeur)}\u00a0%", va="center")
    d.set_xlim(0, 1400)
    d.set_xticks(range(0, 1300, 300))
    d.xaxis.set_major_formatter(FuncFormatter(lambda x, _: nombre(x)))

    for axe, titre in ((g, "Écart de volatilité avec la covariance\n"
                           "empirique (points par an)"),
                       (d, "Rotation (achats + ventes,\n% du portefeuille par an)")):
        axe.set_title(titre, loc="left", fontsize=10, fontweight="bold")
        axe.tick_params(axis="y", length=0, labelcolor=ENCRE)
        axe.spines[["top", "right", "left"]].set_visible(False)
        axe.spines["bottom"].set_color(GRIS)
    poignees = [plt.Line2D([], [], color=c, marker="o", lw=2, label=v)
                for v, c in TEINTES.items()]
    fig.legend(handles=poignees, loc="lower left", bbox_to_anchor=(0.015, 0.095), ncols=2,
               frameon=False)
    fig.text(0.025, 0.025, "Source : Calculs PortfolioLab d'après Kenneth R. French Data "
             "Library, 49 secteurs, 1972-2026.\nBarres : intervalles à 95\u00a0% corrigés pour "
             f"{len(noms)} comparaisons", color=DISCRET, linespacing=1.5)
    return fig


if __name__ == "__main__":
    figure().savefig(DOSSIER / "figure.svg", metadata={"Date": None})
