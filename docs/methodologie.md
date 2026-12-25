# Méthode

Comment chaque méthode de portefeuille est évaluée, et ce que cela ne permet pas de dire.

## Le déroulement

1. Choisir les actions, réparties par secteur.
2. Prendre l'année passée (252 jours de bourse) et estimer le rendement (μ) et le risque (Σ, comment les actions varient ensemble).
3. Choisir les poids, les garder un mois (21 jours de bourse), mesurer le résultat.
4. Recommencer un mois plus loin. Seuls les jours qui suivent chaque décision comptent dans les résultats.

## Les règles

- **Une seule chose change à la fois** : mêmes cours, mêmes dates, mêmes frais pour toutes les méthodes.
- **Pas de regard vers le futur** : les actions disponibles se choisissent à chaque décision, sur la période d'estimation seule. Des
  tests modifient les cours futurs et vérifient que les décisions passées ne bougent pas.
- **Mêmes frais pour tous** : 1/N paie aussi ses échanges.
- **Échecs visibles** : si une décision est impossible, 1/N la remplace et l'échec est compté.
- **Réglages choisis à part** : un réglage ajusté est jugé sur une autre période.
- **Résultats nuls publiés** : une méthode qui n'apporte rien est écrite comme telle.

Sharpe = (rendement annuel composé − taux sans risque) / volatilité. Cette version, dite géométrique, ne se compare pas directement
au Sharpe arithmétique des articles (`pl.sharpe_arithmetic`).

## Les limites

- **Biais de survie** : les actions viennent du S&P 500 d'aujourd'hui. Les niveaux sont trop beaux.
- **Action radiée** : son dernier cours est gardé, donc elle reste à 0 % au lieu de chuter. C'est optimiste, et une méthode qui
  cherche le calme peut la surpondérer.
- **Poids maximal trop bas** : si nombre d'actions × poids maximal approche 1, toutes les méthodes reviennent à 1/N. Viser 2 ou plus.
- **Une seule période**, 2013-2025.

## Vérifier

```bash
pip install -e ".[dev]"
python -m pytest
python test_pipeline.py
```

Tout tourne sans réseau, et à chaque modification sur GitHub. Les poids sont aussi comparés à ceux de PyPortfolioOpt.
