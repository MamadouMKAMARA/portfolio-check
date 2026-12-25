# Les méthodes sont-elles justes, et les résultats attendus ? (2026-12-23)

**En bref.** Les méthodes sont classiques et leurs formules sont justes, après correction de deux écarts
d'exécution (parité de risque et IEWMA). Les résultats vont dans le sens de la littérature. Mais, pour les cinq stratégies comparées, **aucun écart de
Sharpe avec 1/N ne se distingue du hasard** : on ne peut pas dire qu'une méthode est meilleure.

Chiffres : `verif_methodes.py`, sorties `verif_A`, `verif_B` et `verif_hasard` de ce dossier (snapshot
`yfinance_2026-12-23`). Univers A et B : ceux du README. Recherche documentaire **générale**, pas exhaustive ;
la colonne « Lu » dit ce qui a été consulté.

> Chiffres mis à jour le 2026-12-24 avec les poids qui dérivent (B-056), sauf mention « à poids constants ».

## 1. Les formules

Chaque portefeuille a été recalculé à chaque fenêtre (156) par une résolution écrite autrement.

| Méthode | Principe | Verdict |
|---|---|---|
| 1/N | même poids pour tous | juste |
| Variance minimale | poids qui minimisent wᵀΣw | juste (écart de poids ≤ 0,0002) |
| Diversification maximale | maximise (moyenne pondérée des volatilités) / (volatilité du portefeuille) | juste (écart ≤ 0,0001) |
| Parité de risque | chaque titre apporte la même part du risque total | juste **depuis B-054**. Avant, le calcul s'arrêtait trop tôt : les parts différaient de 16 % en moyenne et jusqu'à 126 %. Corrigé, elles sont égales à 10⁻⁹ près ; Sharpe 0,679 → 0,680 (A), 0,693 inchangé (B), à poids constants |
| Max Sharpe, Mean-Variance | Markowitz classique, aversion au risque 3 | formulation standard (validation PyPortfolioOpt existante) |
| Ledoit-Wolf, OAS, EWMA, corrélation constante | estimateurs de Σ usuels | standard |
| IEWMA | volatilité et corrélation estimées à deux vitesses | juste **depuis B-055**. Avant, les vitesses étaient inversées (125 et 21 jours) par rapport à [l'article](https://arxiv.org/abs/2305.19484), et une seule volatilité servait pour toute la fenêtre. Corrigé (63 et 125 jours, réglage de l'article pour les actions) : conditionnement 3 911 → 799, rotation 0,76 → 0,38, Sharpe en variance minimale 0,527 → 0,575, à poids constants |

## 2. Ce que dit la littérature

| Notre résultat | Attendu ? | Source | Lu |
|---|---|---|---|
| Rien ne bat 1/N de façon démontrée | **Oui** : sur 14 modèles et 7 jeux de données, aucun n'est régulièrement meilleur que 1/N | [DeMiguel, Garlappi, Uppal 2009](https://econpapers.repec.org/RePEc:oup:rfinst:v:22:y:2009:i:5:p:1915-1953) | résumé |
| Volatilité : variance minimale < parité de risque < 1/N (13,4 < 15,7 < 17,3 %) | **Oui**, propriété démontrée par Maillard, Roncalli et Teiletche (2010) | citée par [Bruder et Roncalli](https://mpra.ub.uni-muenchen.de/37749/2/MPRA_paper_37749.pdf) | source secondaire |
| Diversification maximale en tête des méthodes sans μ | **Plausible, discuté.** Meilleur Sharpe sur MSCI World 1999-2010, mais étude des promoteurs de la méthode ; optimale seulement si le rendement est proportionnel à la volatilité | [résumé CXO](https://www.cxoadvisory.com/strategic-allocation/most-diversified-portfolio-performance) | source secondaire |
| Variance minimale au Sharpe le plus bas | **Contraire** à une étude sur 1 000 actions américaines, 1968-2012, où elle est la meilleure des trois méthodes de risque | [Clarke, de Silva, Thorley 2013](https://rpc.cfainstitute.org/research/cfa-digest/2013/11/risk-parity-maximum-diversification-and-minimum-variance-an-analytic-perspective-digest-summ) | résumé CFA |
| Changer Σ change peu la volatilité | **Oui** : sans vente à découvert, la covariance empirique fait aussi bien que les estimateurs plus élaborés ; la contrainte joue le rôle du lissage | [Jagannathan, Ma 2003](https://nber.org/papers/w8922) | résumé |
| Max Sharpe très sensible à μ | **Oui** : les erreurs sur μ coûtent environ dix fois plus que celles sur les variances | Chopra, Ziemba 1993, cité par [Herold, Maurer](https://publikationen.ub.uni-frankfurt.de/files/3690/182.pdf) | source secondaire |
| — (avis contraire) | l'optimisation bat 1/N si μ ne vient pas de courtes fenêtres glissantes | [Kritzman, Page, Turkington 2010](https://rpc.cfainstitute.org/research/financial-analysts-journal/2010/in-defense-of-optimization-the-fallacy-of-1n) | résumé |

Pourquoi la variance minimale déçoit ici : son Sharpe tombe à 0,29 – 0,35 après mi-2019, contre 0,97 – 1,18
avant. Explication possible, non testée : elle détient peu de valeurs volatiles, qui ont mené la hausse récente.

## 3. Les biais possibles

| Biais | Mesure | Gravité |
|---|---|---|
| **Hasard** | écart de Sharpe avec 1/N, intervalle à 95 % : diversification max [−0,19 ; +0,38] (A) et [−0,18 ; +0,37] (B). Les intervalles des cinq stratégies comparées contiennent tous zéro. Les variantes du tableau des Σ ne sont pas couvertes : max Sharpe avec corrélation constante et μ EWMA 0,97 a un intervalle entièrement négatif ([−0,92 ; −0,03], univers A), sans correction pour le nombre de variantes | **forte** |
| **Choix des titres** | 12 univers de 40 titres au hasard : diversification max devant 1/N dans 7 cas, écart moyen +0,02 | **forte** |
| **Survivants** | titres du S&P 500 d'aujourd'hui. Non mesurable avec nos données. Une étude trouve jusqu'à 8 % par an de surestimation ([Daniel, Sornette, Wöhrmann](https://arxiv.org/abs/0810.1922)) | **forte sur les niveaux** ; effet inconnu sur le classement |
| **Concentration** | 5 titres apportent 29 – 30 % de la somme des rendements quotidiens de la diversification max (à poids cibles), contre 13 – 14 % pour 1/N | moyenne |
| **Taux sans risque fixe de 4 %** | il pénalise les stratégies peu volatiles. À 0 %, la variance minimale rejoint 1/N dans l'univers A (0,92 contre 0,92) | moyenne |
| **Titres tardifs** | sans eux, la diversification max reste première (0,70 contre 0,64 ; 0,80 contre 0,70) | faible |
| **Poids figés entre deux rebalancements** | **corrigé le 2026-12-24 (B-056).** Avant, le moteur supposait un retour gratuit aux poids cibles chaque jour et sous-estimait la rotation de 1/N (0,002 au lieu de 0,055 dans l'univers A). Le Sharpe a bougé de 0,013 au plus pour les six stratégies, de 0,015 toutes variantes comprises | faible |

A et B partagent des titres : deux résultats semblables ne sont pas deux preuves indépendantes.

## 4. Limites de ce contrôle

- Bootstrap par blocs de 21 séances, 4 000 tirages, sans la correction de
  [Ledoit et Wolf 2008](https://econpapers.repec.org/RePEc:eee:empfin:v:15:y:2008:i:5:p:850-859) : les intervalles exacts seraient sans doute un
  peu plus larges, ce qui renforcerait la conclusion. Plusieurs stratégies comparées sans correction.
- 12 tirages d'univers : ordre de grandeur, pas une probabilité.
- Une seule période (2013-2025), surtout haussière.
