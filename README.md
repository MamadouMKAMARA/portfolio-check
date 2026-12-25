# Portfolio Check

**Compare six méthodes pour répartir un portefeuille d'actions, et dit si l'écart entre elles est réel ou peut venir du hasard.**

![Vue d'ensemble de Portfolio Check : la valeur et les baisses de la diversification maximale depuis 2013, comparées à 1/N, avec le verdict « On ne peut pas conclure »](docs/images/vue_ensemble.webp)

## Essayer

```bash
git clone https://github.com/MamadouMKAMARA/portfolio-check.git && cd portfolio-check
pip install -e .
python -m outil
```

Python 3.10 ou plus. Les résultats sont fournis, rien à télécharger. Le premier lancement peut prendre une minute.

## Résultat : aucune méthode ne bat 1/N de façon démontrée

**1/N** met le même poids sur chaque action. C'est la méthode la plus simple, et **aucun écart avec elle ne se distingue du hasard**.

| Méthode | Sharpe (gain par risque pris) | Volatilité |
|---|---:|---:|
| Sharpe maximal | 0,83 | 17,3 % |
| Diversification maximale | 0,79 | 15,1 % |
| Moyenne-variance | 0,79 | 21,2 % |
| **1/N, la référence** | **0,69** | 17,3 % |
| Parité de risque | 0,67 | 15,7 % |
| Variance minimale | 0,62 | 13,4 % |

*66 à 77 actions du S&P 500, de 2013 à 2025, frais compris. Chaque décision n'utilise que le passé.*

- **Le rendement futur ne se devine pas avec le passé** : cinq façons de l'estimer, aucune ne fait mieux que le hasard.
- **Le risque, lui, se réduit** : la variance minimale varie moins que 1/N (13,4 % contre 17,3 %), sans meilleur Sharpe.

> **Limite.** Seules les actions encore au S&P 500 aujourd'hui sont étudiées. Les entreprises disparues manquent : les résultats
> sont trop beaux.

Pour aller plus loin : [résultats complets et sources](docs/resultats.md) · [méthode](docs/methodologie.md) · [code](docs/modules.md)

## Origine

Suite personnelle d'un travail de groupe, [ML4PM](https://github.com/focapitain/ML4PM), dont vient le code de départ. Merci à ses membres.
