# B-045 — Exemple de simulation et de tests de crise

- **Python** : 3.10.5 | numpy 1.26.4 | pandas 2.2.2
- **portfolio_lab** : v2.0.0

## Paramètres du run

| Paramètre                  | Valeur                                                                                                                                                                                                                                                                                                 |
|:---------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Snapshot de données        | yfinance_2026-12-23                                                                                                                                                                                                                                                                                    |
| Empreinte SHA-256 des prix | 5606d6343cacbdc36b72f460182a914bdbd65195fd01a5f7eabfd692e77f5d45                                                                                                                                                                                                                                       |
| Titres                     | 133 cotés sans trou sur toute la période ; 23 écartés : AMCR, ANET, BE, CEG, COIN, DOW, EXE, FOXA, FTV, GDDY, GEHC, GEV, KHC, META, NWS, NWSA, OKTA, P, PSX, Q, RDDT, SW, VICI. Prix ignorés, avant la cotation américaine : AMCR avant le 2019-06-11 (1778 prix), SW avant le 2024-07-08 (3146 prix). |
| Poids estimés sur          | 2012-01-04 → 2014-01-06                                                                                                                                                                                                                                                                                |
| Simulation et chocs sur    | 2014-01-07 → 2025-12-30 (3014 séances)                                                                                                                                                                                                                                                                 |
| Réglages                   | 5000 trajectoires, horizon 252 séances, blocs circulaires de 21, retour aux cibles toutes les 21 séances, frais 10 pb, graine 42                                                                                                                                                                       |

## Contrôles de santé

_Aucun contrôle enregistré._

## Limites, à lire avec les chiffres

- Description de l'historique, **pas une prévision ni un conseil**. Aucune stratégie n'est déclarée meilleure.
- L'erreur de simulation ne couvre que le nombre fini de trajectoires, pas l'historique court.
- Titres du S&P 500 d'aujourd'hui (biais de survivance) : pertes passées sous-estimées.
- Dates de crise choisies après coup. Chocs : loi normale, queues trop fines.

## Simulation à un an

Capital de départ 1,0. VaR et CVaR en part du capital de départ ; perte maximale en part du plus haut atteint.

### Moyenne passée retirée (par défaut)

|                               | 1/N           | Variance minimale   | CVaR minimale   |
|:------------------------------|:--------------|:--------------------|:----------------|
| Richesse finale moyenne       | 0.994 ± 0.002 | 0.996 ± 0.002       | 0.995 ± 0.002   |
| Richesse finale médiane       | 0.993 ± 0.002 | 0.999 ± 0.002       | 0.996 ± 0.002   |
| Richesse finale, quantile 5 % | 0.738 ± 0.007 | 0.770 ± 0.006       | 0.765 ± 0.006   |
| VaR 5 %                       | 0.262 ± 0.007 | 0.230 ± 0.006       | 0.235 ± 0.006   |
| CVaR 5 %                      | 0.346 ± 0.007 | 0.313 ± 0.007       | 0.311 ± 0.006   |
| Perte maximale médiane        | 0.146 ± 0.001 | 0.122 ± 0.001       | 0.127 ± 0.001   |
| Perte maximale, 5 % pires cas | 0.358 ± 0.005 | 0.339 ± 0.003       | 0.335 ± 0.005   |

_valeur ± erreur-type de simulation_

### Moyenne passée gardée : hausse de titres survivants, à ne pas lire comme un rendement attendu

|                               | 1/N           | Variance minimale   | CVaR minimale   |
|:------------------------------|:--------------|:--------------------|:----------------|
| Richesse finale moyenne       | 1.161 ± 0.003 | 1.160 ± 0.002       | 1.159 ± 0.002   |
| Richesse finale médiane       | 1.160 ± 0.003 | 1.163 ± 0.002       | 1.159 ± 0.002   |
| Richesse finale, quantile 5 % | 0.862 ± 0.008 | 0.895 ± 0.007       | 0.891 ± 0.007   |
| VaR 5 %                       | 0.138 ± 0.008 | 0.105 ± 0.007       | 0.109 ± 0.007   |
| CVaR 5 %                      | 0.237 ± 0.008 | 0.200 ± 0.008       | 0.198 ± 0.007   |
| Perte maximale médiane        | 0.116 ± 0.001 | 0.094 ± 0.001       | 0.097 ± 0.001   |
| Perte maximale, 5 % pires cas | 0.331 ± 0.002 | 0.324 ± 0.004       | 0.316 ± 0.002   |

_valeur ± erreur-type de simulation_

### 1/N : effet de la longueur de bloc

|                               |   bloc de 1 |   bloc de 5 |   bloc de 21 |   bloc de 63 |
|:------------------------------|------------:|------------:|-------------:|-------------:|
| Richesse finale moyenne       |       0.996 |       0.999 |        0.994 |        0.989 |
| Richesse finale médiane       |       0.985 |       0.991 |        0.993 |        0.992 |
| Richesse finale, quantile 5 % |       0.733 |       0.741 |        0.738 |        0.769 |
| VaR 5 %                       |       0.267 |       0.259 |        0.262 |        0.231 |
| CVaR 5 %                      |       0.32  |       0.319 |        0.346 |        0.302 |
| Perte maximale médiane        |       0.17  |       0.161 |        0.146 |        0.14  |
| Perte maximale, 5 % pires cas |       0.325 |       0.328 |        0.358 |        0.392 |

_bloc de 1 = tirage indépendant, sans dépendance dans le temps_

## Rejeu de crises

De clôture à clôture, frais d'achat compris.

### Titres du S&P 500

| Portefeuille      | Crise                 | Statut                                                                                               | Début      | Fin        |   Séances |   Rendement (%) |   Perte maximale (%) |   Pire jour (%) | Titres exclus   |   Poids exclu (%) |
|:------------------|:----------------------|:-----------------------------------------------------------------------------------------------------|:-----------|:-----------|----------:|----------------:|---------------------:|----------------:|:----------------|------------------:|
| 1/N               | Crise financière 2008 | non rejouée : période 2008-09-12 → 2009-03-09 hors des données, qui vont du 2012-01-03 au 2025-12-30 | 2008-09-12 | 2009-03-09 |       nan |           nan   |                nan   |           nan   |                 |               nan |
| 1/N               | COVID-19 2020         | rejouée                                                                                              | 2020-02-19 | 2020-03-23 |        23 |           -37   |                 37   |           -12   |                 |                 0 |
| 1/N               | Resserrement 2022     | rejouée                                                                                              | 2022-01-03 | 2022-10-12 |       195 |           -15.3 |                 18.1 |            -4   |                 |                 0 |
| Variance minimale | Crise financière 2008 | non rejouée : période 2008-09-12 → 2009-03-09 hors des données, qui vont du 2012-01-03 au 2025-12-30 | 2008-09-12 | 2009-03-09 |       nan |           nan   |                nan   |           nan   |                 |               nan |
| Variance minimale | COVID-19 2020         | rejouée                                                                                              | 2020-02-19 | 2020-03-23 |        23 |           -36.5 |                 36.5 |           -11.5 |                 |                 0 |
| Variance minimale | Resserrement 2022     | rejouée                                                                                              | 2022-01-03 | 2022-10-12 |       195 |            -7   |                 12.3 |            -3.2 |                 |                 0 |
| CVaR minimale     | Crise financière 2008 | non rejouée : période 2008-09-12 → 2009-03-09 hors des données, qui vont du 2012-01-03 au 2025-12-30 | 2008-09-12 | 2009-03-09 |       nan |           nan   |                nan   |           nan   |                 |               nan |
| CVaR minimale     | COVID-19 2020         | rejouée                                                                                              | 2020-02-19 | 2020-03-23 |        23 |           -36   |                 36   |           -10.8 |                 |                 0 |
| CVaR minimale     | Resserrement 2022     | rejouée                                                                                              | 2022-01-03 | 2022-10-12 |       195 |            -0.4 |                 10.7 |            -3.4 |                 |                 0 |

### 49 secteurs de Kenneth French, 2008 seulement

| Portefeuille      | Crise                 | Statut   | Début      | Fin        |   Séances |   Rendement (%) |   Perte maximale (%) |   Pire jour (%) | Titres exclus   |   Poids exclu (%) |
|:------------------|:----------------------|:---------|:-----------|:-----------|----------:|----------------:|---------------------:|----------------:|:----------------|------------------:|
| 1/N               | Crise financière 2008 | rejouée  | 2008-09-12 | 2009-03-09 |       121 |           -50.1 |                 50.2 |            -9.5 |                 |                 0 |
| Variance minimale | Crise financière 2008 | rejouée  | 2008-09-12 | 2009-03-09 |       121 |           -36.4 |                 36.4 |            -7.1 |                 |                 0 |
| CVaR minimale     | Crise financière 2008 | rejouée  | 2008-09-12 | 2009-03-09 |       121 |           -38.3 |                 38.3 |            -7.1 |                 |                 0 |

_poids estimés du 2006-09-13 au 2008-09-12 ; snapshot french49_2026-12-24 ; à ne pas comparer aux titres ci-dessus_

## Chocs hypothétiques à un mois (21 séances)

Loi normale de moyenne nulle, covariance empirique de la période simulée.

### 1/N

|                                                  |   Volatilité (%) |   VaR (%) |   CVaR (%) |   Multiple de la référence |
|:-------------------------------------------------|-----------------:|----------:|-----------:|---------------------------:|
| Référence                                        |             5    |      8.22 |      10.31 |                       1    |
| Volatilités × 2                                  |            10    |     16.45 |      20.63 |                       2    |
| Corrélations à mi-chemin de 1                    |             7.08 |     11.65 |      14.61 |                       1.42 |
| Corrélations à 1                                 |             8.68 |     14.27 |      17.9  |                       1.74 |
| Volatilités × 2 et corrélations à mi-chemin de 1 |            14.16 |     23.3  |      29.22 |                       2.83 |

### Variance minimale

|                                                  |   Volatilité (%) |   VaR (%) |   CVaR (%) |   Multiple de la référence |
|:-------------------------------------------------|-----------------:|----------:|-----------:|---------------------------:|
| Référence                                        |             4.3  |      7.07 |       8.87 |                       1    |
| Volatilités × 2                                  |             8.6  |     14.14 |      17.74 |                       2    |
| Corrélations à mi-chemin de 1                    |             6    |      9.87 |      12.38 |                       1.4  |
| Corrélations à 1                                 |             7.32 |     12.03 |      15.09 |                       1.7  |
| Volatilités × 2 et corrélations à mi-chemin de 1 |            12    |     19.74 |      24.75 |                       2.79 |

### CVaR minimale

|                                                  |   Volatilité (%) |   VaR (%) |   CVaR (%) |   Multiple de la référence |
|:-------------------------------------------------|-----------------:|----------:|-----------:|---------------------------:|
| Référence                                        |             4.43 |      7.28 |       9.14 |                       1    |
| Volatilités × 2                                  |             8.86 |     14.57 |      18.27 |                       2    |
| Corrélations à mi-chemin de 1                    |             6.2  |     10.19 |      12.78 |                       1.4  |
| Corrélations à 1                                 |             7.56 |     12.44 |      15.6  |                       1.71 |
| Volatilités × 2 et corrélations à mi-chemin de 1 |            12.4  |     20.39 |      25.57 |                       2.8  |
