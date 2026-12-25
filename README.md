# Portfolio Check

**Portfolio Check compare six méthodes pour répartir un portefeuille d'actions, et dit si l'écart entre elles est réel ou peut venir
du hasard.**

![Vue d'ensemble de Portfolio Check : la valeur et les baisses de la diversification maximale depuis 2013, comparées à 1/N, avec le verdict « On ne peut pas conclure »](docs/images/vue_ensemble.webp)

L'outil s'ouvre dans le navigateur et tourne en local, sans Internet. Quatre pages : Vue d'ensemble, Simulation, Crises, Peut-on conclure ?
Le code de calcul est dans le paquet Python `portfolio_lab`.

## Ce que j'ai trouvé

Test sur des actions du S&P 500, de janvier 2013 à décembre 2025. Chaque mois, la méthode choisit ses poids avec l'année
passée seulement, puis on mesure la suite. Frais de 0,1 % par échange, 10 % au plus par action.

### 1. Aucune méthode ne bat 1/N de façon démontrée

**1/N** met le même poids sur chaque action : c'est la référence. **Aucun écart de Sharpe avec 1/N ne se distingue du hasard.**

| Méthode | Sharpe (A) | Sharpe (B) | Volatilité (A / B) | Estime le rendement ? |
|---|---:|---:|---:|---|
| Sharpe maximal | 0,83 | 0,71 | 17,3 % / 17,3 % | oui |
| Diversification maximale | 0,79 | 0,80 | 15,1 % / 15,1 % | non |
| Moyenne-variance | 0,79 | 0,79 | 21,2 % / 21,7 % | oui |
| **1/N, la référence** | **0,69** | **0,70** | 17,3 % / 17,0 % | non |
| Parité de risque | 0,67 | 0,69 | 15,7 % / 15,6 % | non |
| Variance minimale | 0,62 | 0,58 | 13,4 % / 13,5 % | non |

- **Sharpe** : gain par risque pris, au-dessus d'un taux sans risque de 4 %. **Volatilité** : ampleur des variations sur un an.
- **A et B** : deux groupes d'actions répartis par secteur (66 au début et 77 à la fin pour A, 86 puis 98 pour B).
- **Exemple** : la diversification maximale dépasse 1/N de 0,10 dans A, mais l'écart réel peut aller de −0,19 à +0,38 (intervalle
  à 95 %). L'outil affiche +0,08, car son test utilise une autre formule du Sharpe, dite arithmétique.

> Les niveaux de rendement et de Sharpe sont trop beaux : voir [les limites](#limites).

### 2. Le rendement futur ne se devine pas avec le rendement passé

Cinq façons d'estimer le rendement ont été testées dans le groupe B. Le lien entre le classement prévu et le classement réel des
actions va de −0,02 à +0,02, sur une échelle de −1 à 1. Aucun ne se distingue de zéro (marges de ± 0,03 à ± 0,10).
**Conséquence** : le bon score du Sharpe maximal est fragile. Dans A, il passe de 0,83 à 0,36 si l'on change cette seule estimation.

### 3. Une mesure du risque plus savante change surtout les échanges

Sur 49 secteurs américains, de 1972 à 2026, sept mesures du risque sont comparées à la plus simple, pour la variance minimale.
Pour cinq d'entre elles, l'écart de volatilité est négligeable (seuil fixé d'avance : 0,5 point). Pour les deux autres, la
volatilité est plus forte, sans que l'on sache si l'écart dépasse ce seuil. La **part échangée**, elle, va de 202 à 1 142 % par an.

**Sources** : [tableau du recalcul](docs/recalculs/recalcul_readme__yfinance_2026-12-23.md) ·
[intervalles et biais](docs/recalculs/methodes_et_litterature.md) · [étude sur 54 ans](docs/etudes/sigma_french.md) ·
[résultats complets](docs/resultats.md)

## Limites

- **Biais de survie.** Les actions viennent du S&P 500 d'aujourd'hui : celles qui ont disparu manquent. C'est la limite la plus
  forte sur les niveaux, et elle n'est pas mesurable avec ces données.
- **Actions radiées.** Une action qui cesse de coter reste à 0 % au lieu de chuter : c'est optimiste.
- **Une seule période.** 2013-2025 est surtout une période de hausse. Rien ne dit que l'ordre des méthodes tiendrait ailleurs.
- **Le choix des actions compte.** Sur 12 groupes de 40 actions tirés au hasard, la diversification maximale ne dépasse 1/N que
  7 fois. Les groupes A et B ont des actions en commun : ce ne sont pas deux preuves indépendantes.
- **Un petit écart resterait invisible.** Dans A, selon la méthode, il faudrait un écart de Sharpe d'environ 0,12 à 0,54 pour le voir 8 fois sur 10.
  « On ne peut pas conclure » ne veut donc pas dire « les méthodes se valent ».
- **Frais simplifiés.** 0,1 % par échange est une hypothèse. Ni impôts, ni effet des gros ordres sur les cours.

Cet outil décrit le passé. Ce n'est ni une prévision, ni un conseil d'investissement.

## Lancer l'outil

Il faut Python 3.10 ou plus. Les résultats sont fournis : aucun cours à télécharger.

```bash
git clone https://github.com/MamadouMKAMARA/portfolio-check.git && cd portfolio-check
pip install -e .
python -m outil
```

Le premier lancement peut prendre une minute.

Les cours ne sont pas distribués. Sans eux, tout s'affiche, mais « Autres réglages » ne peut pas lancer de nouveau calcul
([détails](outil/README.md)).

## Utiliser le code

Cet exemple tourne sans Internet, sur des cours inventés : ses chiffres ne disent rien du marché.

```python
import pandas as pd
import portfolio_lab as pl

actions = pd.DataFrame({"sector": ["Tech"] * 10 + ["Santé"] * 10 + ["Énergie"] * 10},
                       index=[f"A{i:02d}" for i in range(30)])
cours = pl.make_synthetic_prices(actions, start="2019-01-01", end="2025-12-31", seed=7)

reglages = pl.ExperimentConfig(cov_estimator=pl.LedoitWolfCovariance(), objective="min_variance",
                               optimizer=pl.CVXPYOptimizer(), w_max=0.10, risk_free_annual=0.04)
resultat = pl.run_walk_forward(cours, reglages)
print(resultat.metrics)  # la méthode, puis 1/N
```

## Comment c'est vérifié

- **Pas de regard vers le futur** : les poids sont choisis sur le passé seul, et des tests le contrôlent.
- **Mêmes frais pour tous** : 1/N paie aussi les siens.
- **Échecs visibles** : une décision impossible est remplacée par 1/N et comptée.
- **Contrôle extérieur** : les poids sont comparés à ceux de la bibliothèque [PyPortfolioOpt](tests/test_pypfopt_validation.py).
- **Chiffres reproductibles** : les cours sont figés et datés, et leur empreinte est vérifiée ([détails](data/manifests/README.md)).
- **Tests automatiques**, sans réseau, à chaque demande de fusion : `pip install -e ".[dev]"`, puis `python -m pytest`.

## Carte du dépôt

| Dossier | Contenu |
|---|---|
| [`outil/`](outil/README.md) | l'outil web et ses résultats fournis |
| [`portfolio_lab/`](docs/modules.md) | le paquet Python : estimations, méthodes, évaluation |
| [`notebooks/`](notebooks/README.md) | trois comparaisons détaillées |
| [`scripts/`](scripts) | les calculs qui redonnent les chiffres publiés |
| [`tests/`](tests) | la suite de tests |
| [`docs/`](docs) | [résultats](docs/resultats.md), [méthode](docs/methodologie.md), [étude sur 54 ans](docs/etudes/sigma_french.md), tableaux de calcul |

## Et ensuite

Le projet est utilisable tel quel, et en pause. Les pistes, par ordre d'intérêt :

1. **Réduire le biais de survie**, avec la composition du S&P 500 à chaque date. Il faut des données payantes.
2. **Prévoir le risque plutôt que le rendement**, avec des modèles de volatilité (GARCH) puis de l'apprentissage automatique.
3. **Mieux traiter les cours manquants**, avec une seule règle partout.

## Origine

Portfolio Check part de [ML4PM](https://github.com/focapitain/ML4PM), un projet de groupe à Télécom Paris qui compare des méthodes
de portefeuille ; merci à ses membres. J'ai continué seul, avec une autre question : l'écart entre ces méthodes est-il réel, ou dû au
hasard ? J'ai pour cela revu le moteur de calcul, et ajouté les tests statistiques, les crises rejouées et l'outil web.
