# Réglages du recalcul des chiffres publiés

**But.** `python scripts/recalcul_readme.py --snapshot <nom>` recalcule, hors ligne, les chiffres de
« Principaux enseignements » à partir d'un snapshot de prix bruts, et compare avant/après B-039.
Couvre aussi B-047 (contrôle des titres radiés ou
troués). Le script **ne modifie pas le README** et ne télécharge rien.

Mots utilisés : *snapshot*, fichier de prix daté dont l'empreinte (SHA-256 des valeurs) est notée dans un
*manifest* versionné ; *séance*, une ligne du tableau de prix ; *fenêtre*, 252 séances d'estimation suivies
de 21 séances de détention ; *IC*, corrélation de rang (Spearman) entre le rendement prévu et réalisé ;
*μ*, rendement espéré ; *Σ*, matrice de covariance ; *1/N*, portefeuille équipondéré.

## Réglages communs (repris des notebooks et des rapports de juin)

| Réglage | Valeur |
|---|---|
| Univers Σ | `StratifiedBySector(80, seed=42)` (77 titres), notebook `covariance` |
| Univers μ | `StratifiedBySector(100, seed=42)` (99 titres), notebook `return` |
| Constituants | le snapshot nommé par le manifest des prix (jamais Wikipédia) |
| Fenêtre / détention | 252 / 21 séances, quotidien |
| Coûts, taux sans risque | 10 bps (0,10 % du montant échangé), 4 % |
| Portefeuille | long seulement, poids ≤ 10 %, rendements simples, solveur CLARABEL, aversion au risque 3 |
| Sharpe | géométrique : (CAGR − 4 %) / volatilité annualisée ; CAGR = rendement annuel composé |
| Avant / après B-039 | `clean_prices_in_sample` / `clean_prices`, **même snapshot**, mêmes réglages ; rendements `drop="all"` dans les deux cas |

## Chiffres à recalculer

| README | Définition | Calcul | Source de juin (`notebooks/results/`, non versionné) |
|---|---|---|---|
| « ≈ 70–85 actifs » | titres après nettoyage, et titres utilisés à la première et à la dernière fenêtre | les deux univers | 69 : `covariance__2026-06-10_065708` ; 84 : `return__2026-06-10_014932` |
| Point 1, IC | moyenne sur les fenêtres de l'IC entre μ̂ et le rendement moyen réalisé | `rolling_mean_eval`, univers μ, avec le nombre de fenêtres où l'IC est défini ; SampleMean, RollingMean(63), EWMAMean(0.94), JamesStein, PCAFactor(3), **une colonne chacun** | `return__2026-06-10_014932` : +0,0122 ; −0,0125 ; −0,012 ; −0,0349 ; −0,0012 |
| Point 2, Sharpe par stratégie | Sharpe hors échantillon, Σ = Ledoit-Wolf | 1/N, variance minimale, parité de risque, diversification max, Mean-Variance (`max_utility`), max Sharpe, sur les **deux** univers ; `max_utility` avec chacun des 5 μ sur l'univers μ | `014932` ; les fourchettes du README viennent de plusieurs runs (voir ci-dessous) |
| Point 3, CAGR | CAGR et volatilité par estimateur de Σ, avec l'étendue (max − min) des deux | univers Σ ; `min_variance` **et** `max_sharpe` ; Rolling-120, EWMA 0.94, EWMA 0.97, IEWMA(125, 21), Ledoit-Wolf, OAS, corrélation constante | `covariance__2026-06-10_065708` |
| Point 3, conditionnement | moyenne sur les fenêtres du rapport plus grande / plus petite valeur propre de Σ | `cov_eval_summary` (`demean=False`) | idem : 225 (Ledoit-Wolf), 24 722 (EWMA 0.94) |
| Point 3, stabilité | variation relative moyenne de Σ (`temporal_stability`) et rotation des poids | idem | idem |
| Point 4, écart PyPortfolioOpt | données de test | **non concerné** | — |

Précision sur juin : les lignes « MaxSharpe / X » de `014932` ont en réalité tourné en `max_utility`
(la ligne « MaxSharpe / SampleMean » et la ligne « Mean-Variance (utility) » valent toutes deux 0,7952).
Le script écrit `max_utility`.

**Fourchettes de Sharpe (point 2) : non reproductibles telles quelles.** Elles mélangent des runs de 41 à 84
titres, de périodes et de fenêtres différentes ; les 156 titres téléchargés ne les régénèrent pas. Le script
donne une valeur par univers, et l'étendue sur les deux univers. Elle n'est pas comparable à celle de juin.

## Réglages ambigus : paramètres explicites, défaut proposé

| Option | Défaut | Autres valeurs | Pourquoi ce défaut |
|---|---|---|---|
| `--mu-covariance` (μ du run Σ ; n'agit que sur `max_sharpe`) | `ewma-0.97` | `ewma-0.9` (notebook actuel), `sample` (README) | c'est le réglage du run qui a produit « 13–15 % » |
| `--mu-strategies` (μ du tableau des stratégies) | `sample` | `rolling`, `ewma-0.94`, `james-stein`, `pca` | réglage de `014932`. Le notebook prend le μ de meilleur IC : ce choix pourrait différer entre avant et après, donc changer autre chose que le nettoyage |
| `--seuil-absence` (séances) | `20` | entier ≥ 0 | validé le 2026-12-24 (B-047) |
| `--sans-cotation TITRE` | aucun | titre entièrement vide à accepter | un téléchargement raté ne doit pas réduire l'univers en silence |

## Règles

- Ordre : charger en vérifiant l'empreinte → contrôler les prix **bruts** de tout le snapshot → choisir
  l'univers → nettoyer → calculer. Un refus sort avec un code non nul et n'écrit aucun résultat.
- Absence : plus longue suite de séances sans prix **après la première cotation** (un titre tardif vaut 0).
  Au-delà du seuil, arrêt. Ce contrôle ne choisit aucun titre.
- Deux lancements donnent le même fichier, octet pour octet : ni date, ni durée, ni chemin dans la sortie.
- La sortie cite le snapshot et son empreinte, les constituants, les réglages, le commit (et « modifié » si
  des fichiers suivis ont changé) et les versions des bibliothèques.
- Toute source de manifest autre que `yfinance` marque la sortie « DONNÉES SIMULÉES ».
- Calcul découpé en parties (univers × nettoyage × bloc), gardées dans `results/` et reprises si rien n'a
  changé (prix, constituants, réglages, code, bibliothèques). `--partie` en calcule une seule.

## Critères de réussite

Tests hors ligne (`tests/test_recalcul_readme.py`) rouges puis verts ; essai complet sur 156 titres simulés,
2012-2025, deux lancements identiques ; suite complète et ruff verts ; aucune valeur golden ni le moteur
modifiés ; README inchangé.

## Essai sur prix simulés (2026-12-23)

156 titres, 3 653 séances, 2012-2025, dont 24 cotés tard et 20 avec de petits trous (au plus 7 séances).
Durée : 284 à 294 s ; mémoire au plus 340 Mo environ ; 14 parties d'au plus 53 s environ. Deux lancements avec deux
dossiers de parties neufs : fichiers identiques. 21 tests (18 rouges avant le script, puis 3 ajoutés). Cassés
exprès dans une copie : contrôle après nettoyage, même nettoyage avant et après, seuil décalé d'un. Chaque casse
fait échouer des tests.
