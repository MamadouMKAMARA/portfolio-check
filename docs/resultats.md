# Résultats complets

> Version détaillée des trois résultats du [README](../README.md). Rappel des mots : **μ** = rendement espéré, **Σ** = covariance
> (comment les actions varient, seules et ensemble), **OOS** = hors échantillon, sur des dates que la méthode n'a pas vues.

## Principaux enseignements (résultats OOS réels)

> **D'où viennent ces chiffres.** Recalcul du 2026-12-24, sans la fuite B-039 et avec des poids qui dérivent entre deux
> rebalancements (B-056), sur le snapshot
> `yfinance_2026-12-23` (156 titres, 2012-01-03 → 2025-12-30, SHA-256 des prix `5606d634…7f5d45`).
> Walk-forward : fenêtre 252 j, détention 21 j, coûts 10 bps, rf 4 %, poids ≤ 10 %. Hors échantillon de
> janvier 2013 à décembre 2025, 156 fenêtres. Deux univers stratifiés par secteur : **A** (66 titres au début,
> 77 à la fin) et **B** (86 puis 98). Tableau complet, avec l'avant/après :
> [`docs/recalculs/`](recalculs/recalcul_readme__yfinance_2026-12-23.md).

> ⚠️ **À lire avec prudence.** Les titres viennent du S&P 500 d'**aujourd'hui** : ce sont des survivants, donc
> les niveaux de rendement et de Sharpe sont optimistes. Une seule période est testée. **Pour les cinq
> stratégies du tableau, aucun écart de Sharpe avec 1/N ne se distingue du hasard**, dans les deux univers (intervalles à 95 %). Contrôle des formules, des biais, et
> comparaison à la littérature : [`methodes_et_litterature.md`](recalculs/methodes_et_litterature.md).

**1. μ est (quasi) imprévisible.** L'*Information Coefficient* (IC, corrélation de rang entre μ̂ et le
rendement réalisé) n'est distinguable de zéro pour **aucun** des cinq estimateurs (univers B).

| Estimateur de μ | SampleMean | RollingMean | EWMA | PCA factor | James-Stein |
|---|---|---|---|---|---|
| **IC de Spearman** (moyen, OOS) | +0,015 | −0,007 | −0,007 | +0,015 | −0,022 |
| Marge d'erreur à 95 % | ± 0,036 | ± 0,032 | ± 0,031 | ± 0,045 | ± 0,096 |

*James-Stein : IC défini sur 27 fenêtres sur 156 ; ailleurs, il donne le même μ à tous les titres. Marges :
[`docs/recalculs/marge_ic.py`](recalculs/marge_ic.py).*

**2. Rien ne bat l'équipondéré 1/N de façon démontrée**, comme chez DeMiguel et al. (2009). La
diversification maximale a un Sharpe plus élevé dans les deux univers, mais l'écart (+0,10) peut venir du
hasard : intervalle à 95 % de −0,19 à +0,38 dans l'univers A, et sur 12 univers de 40 titres tirés au sort, elle n'est devant que
7 fois. Σ = Ledoit-Wolf, μ = SampleMean :

| Stratégie | Sharpe, univers A | Sharpe, univers B | Volatilité (A / B) | Dépend de μ ? |
|---|---|---|---|---|
| Max Diversification | 0,79 | 0,80 | 15,1 % / 15,1 % | non |
| **Équipondéré 1/N** | **0,69** | **0,70** | 17,3 % / 17,0 % | non |
| Risk Parity | 0,67 | 0,69 | 15,7 % / 15,6 % | non |
| Min Variance | 0,62 | 0,58 | 13,4 % / 13,5 % | non |
| Max Sharpe | 0,83 | 0,71 | 17,3 % / 17,3 % | **oui** |
| Mean-Variance (`max_utility`) | 0,79 | 0,79 | 21,2 % / 21,7 % | **oui** |

*Ces Sharpe sont géométriques, `(CAGR − r_f) / vol` : non comparables tels quels aux Sharpe
arithmétiques de la littérature ; `pl.sharpe_arithmetic` calcule cette variante.*

> ⚠️ **Les bons scores des méthodes qui utilisent μ sont fragiles.** Changer seulement l'estimateur de μ
> suffit à les défaire : Max Sharpe passe de 0,83 à 0,36 dans l'univers A (SampleMean → EWMA λ=0,97), et
> Mean-Variance va de 0,46 à 0,79 selon les cinq estimateurs dans l'univers B. Comme aucun n'a d'IC
> démontré, rien ne permet de choisir le bon à l'avance.

**3. Changer d'estimateur de Σ change surtout la stabilité, et pas seulement le risque.** Entre les 7
estimateurs (univers A) :

| Écart entre le plus haut et le plus bas | Variance minimale | Max Sharpe |
|---|---|---|
| CAGR | 2,9 points (9,8 à 12,7 %) | 2,3 points (8,4 à 10,7 %) |
| Volatilité | 1,1 point (13,4 à 14,5 %) | 1,5 point (16,0 à 17,4 %) |

Le rendement varie donc **plus** que la volatilité : l'ancienne conclusion « Σ agit sur le risque, pas le
rendement » ne tient pas. Ce qui change beaucoup : le **conditionnement** (Ledoit-Wolf ≈ 219, EWMA λ=0,94
≈ 31 200) et la **rotation** du portefeuille à chaque rebalancement (0,27 contre 1,03 en variance minimale).
La baisse du risque vient surtout de l'**objectif** : 13,4 % de volatilité en variance minimale contre 17,3 %
pour 1/N. C'est cohérent avec Jagannathan et Ma (2003) : sans vente à découvert, un Σ plus élaboré apporte peu.

**Confirmé en partie sur 54 ans.** Une [étude séparée](etudes/sigma_french.md), au protocole écrit avant les données, compare 8 estimateurs sur
49 secteurs américains (1972-2026, variance minimale). Au seuil de 0,5 point de volatilité par an, 5 sur 7 ont un écart négligeable avec
la covariance empirique ; EWMA λ=0,94 et corrélation constante sont plus volatils, sans que l'importance soit établie. La rotation va de 202 à 1 142 % par an.

**4. Implémentation fiable.** Validation croisée contre **PyPortfolioOpt** : écart L1 des poids
= **10⁻⁶** (mêmes μ, Σ en entrée). Formes fermées (MVP, tangent) vérifiées ; PSD garantie pour
EWMA/IEWMA.

> **Lecture d'ensemble.** La valeur d'un portefeuille quantitatif est dans le **contrôle du risque**
> (objectif, contraintes, diversification, Σ stable) — pas dans la **prédiction du rendement** (μ), qui
> reste hors de portée ici. Réduire le risque ne garantit pas un meilleur Sharpe : la variance minimale a la
> volatilité la plus basse, et un Sharpe inférieur à celui de 1/N.
