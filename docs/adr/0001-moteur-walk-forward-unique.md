# ADR 0001 — Un seul moteur walk-forward hors échantillon

- **Statut : Accepté le 2026-12-22, avec un amendement** (ci-dessous). Points 1 à 3 appliqués
  au code le 2026-12-22, trois des corrections du point 4 le 2026-12-24 (voir « Appliqué » ci-dessous).
- **Amendement (2026-12-22)** : avant l'étape (a), ajouter aux données golden un cas avec un trou
  de prix intérieur, pour que le `ffill` de A et de B soit testé. Les valeurs déjà figées ne
  doivent pas changer. À noter : B-038 a ré-ancré 57 valeurs golden après la rédaction de cet ADR.
- **Appliqué (2026-12-22, B-020)** : points 1 à 3 faits (`portfolio_lab/walk_forward.py`, façades,
  évaluations), sans changer un chiffre ; B compte en plus ses replis dans `history["fallback"]`.
  **Point 4** : F4 fait (B-021) ; le 2026-12-24, fenêtre courte (F15), replis comptés et « Average turnover » par
  rebalancement, puis poids dérivants (B-056). **Reste** la règle unique
  pour les prix troués. Le Contexte ci-dessous décrit l'état
  d'avant l'unification.
- Date : 2026-12-10 · Backlog : B-020 (P2) · Audit : F15, F4, §2.2 · Ticket : T-023 (étape 1)
- Garde-fou : `tests/test_golden_walk_forward.py` (valeurs figées du comportement actuel)

## Contexte

Les règles du projet gardent l'invariant « ne pas modifier `backtest.py` », hérité du cours. Cet invariant a fait naître
trois moteurs walk-forward parallèles :

| Moteur | Où | Utilisé par |
|---|---|---|
| A | `backtest.walk_forward_backtest` | `run_walk_forward`, `benchmarking`, l'adaptateur |
| B | `markowitz.markowitz_walk_forward` (boucle sur `cov_eval._iter_windows`) | `run_markowitz_benchmark` |
| C | `cov_eval._iter_windows` | `rolling_cov_eval`, `mean_eval.rolling_mean_eval` |

Les golden tests figent ces écarts (sauf mention « non figé »), sur des données synthétiques :

| Écart | A (`backtest.py`) | B / C | Figé par |
|---|---|---|---|
| Dernière fenêtre courte (F15) | gardée dès 1 observation | `len(test) ≥ 2` exigé | `test_frozen_divergences_between_engines` (A a 1 rebalancement de plus) |
| « Average turnover » | moyenne sur **tous les jours** de l'historique | moyenne sur les seuls jours où turnover > 0 | même test (identités `turnover_sum / history_rows` et `turnover_sum / turnover_nonzero`) |
| « Rebalances » | `Rebalance count` = toutes les fenêtres | `Rebalances` = fenêtres à turnover > 0 | idem |
| Échec de l'optimiseur | repli `equal_weight` ou `previous` (config), **compté** (`Fallback count`) | repli « précédent sinon 1/N », **non compté** | A : cas `bt_fallback_*` ; B : `test_markowitz_fallback_previous_else_equal_weight` |
| Normalisation des poids | `_normalize_weights` : somme 1, clip ≥ 0 si long-only | poids du solveur tels quels (levier suivi) | métriques figées |
| Benchmark | oui (`benchmark_config`) | non | cas `bt_invvol_vs_minvar` |
| Sélection d'actifs par fenêtre (F4) | actif gardé s'il n'a aucun NaN sur train **et test** | même règle | **non figé** : `columns_first/last` ne figent que l'entrée tardive, écartée par le filtre du train |

**Rendements : pas d'écart entre A et B.** Les deux font `ffill` puis `pct_change`
(`backtest.py:135`, `markowitz.py:163`) : un trou devient un rendement nul. C ne calcule pas les
rendements, il reçoit ceux de l'appelant. `test_pipeline.py:197` et `notebooks/covariance.ipynb`
lui passent `compute_returns`, qui fait `dropna(how="any")` (`returns.py:15`) : une ligne avec un
NaN est supprimée pour tous les actifs.

> **2026-12-22 (B-021) : F4 est corrigé.** La sélection se fait sur l'estimation seule, dans
> `walk_forward.iter_windows`. La ligne F4 du tableau et le paragraphe suivant décrivent l'état
> **avant** correction.

**F4 ne se déclenche pas depuis des prix.** Après `ffill`, un NaN ne subsiste qu'avant la
première cotation : l'actif est alors écarté par le filtre de la fenêtre d'estimation. Le filtre de
la fenêtre de détention (`backtest.py:161`, même règle dans `_iter_windows`) n'agit que si
l'appelant fournit ses propres rendements. Le retirer de A laisse toute la suite verte. Un actif
retiré de la cote reste dans l'univers avec des rendements nuls.

Deux métriques portent le même nom avec deux définitions, à un facteur d'environ `step` près.
Sur la fixture, `bt_minvar_lw` affiche 0,0083, soit 3,68 de turnover cumulé sur 441 jours,
alors que le même flux ramené à ses 23 rebalancements donnerait 0,16. `mk_linear` affiche 0,48,
soit 10,47 sur 22 rebalancements. Comparer deux tableaux de résultats d'un moteur à l'autre est
donc trompeur aujourd'hui.

## Décision proposée

1. **Un seul itérateur de fenêtres**, partagé : `iter_windows(returns, window, step, *,
   min_test_len)`. Il renvoie `(date, train, test)` et applique la sélection par fenêtre
   actuelle. `min_test_len` vaut 1 pour A et 2 pour B et C, ce qui reproduit **exactement** le
   comportement actuel.
2. **Un seul moteur de portefeuille** (boucle, coûts, turnover, NAV, historique, poids) qui reçoit
   une fonction « poids pour cette fenêtre » et une politique de repli explicite.
   `walk_forward_backtest` et `markowitz_walk_forward` deviennent des **façades** : signatures,
   colonnes et noms de métriques restent inchangés.
3. Ordre : (a) l'itérateur, (b) la façade de `backtest.py`, (c) celle de `markowitz`, (d) les
   évaluations. **À chaque étape, les golden tests restent verts sans régénération.** C'est le
   critère d'acceptation : un refactoring qui change un nombre n'en est pas un.
4. **Ensuite seulement**, les corrections de fond, une par ticket, chacune avec une
   régénération justifiée des valeurs figées :
   - F15 : une seule règle de fenêtre courte, à choisir.
   - F4 (**corrigé par B-021**, 2026-12-22, golden inchangés) : garder l'actif et traiter les NaN
     du test en aval. F4 n'est pas figé par les golden
     tests et ne se déclenche pas depuis des prix (filtre `backtest.py:161`, voir Contexte).
   - « Average turnover » : un seul nom par définition, par exemple « turnover moyen par
     rebalancement » et « turnover moyen journalier ».
   - Replis : toujours comptés.
   - Rendements : une seule règle pour les trous entre A/B (`ffill`) et les rendements donnés à C.
5. Lever l'invariant et ajouter la décision aux [principes](../principes.md) **lors de l'acceptation de cet
   ADR**, pas avant.

## Conséquences

- Plus de dette de duplication. Toute correction méthodologique se fait une fois et vaut pour
  les trois usages.
- `backtest.py` change : c'est la levée de l'invariant. Les signatures publiques restent stables
  pour les notebooks et l'interface.
- Les nombres publiés à partir du moteur B ou des évaluations ne bougent pas pendant les étapes
  1 à 3. Ils bougeront à l'étape 4, avec un ticket et une justification pour chaque changement.

## Alternatives écartées

- **Garder trois moteurs et seulement documenter les écarts** : la dette reste et les métriques
  homonymes continuent de tromper.
- **Corriger F4 et F15 pendant l'unification** : on ne saurait plus si un écart de golden vient du
  refactoring ou de la correction.
- **Faire du moteur B la base** : il ne connaît ni benchmark ni replis comptés, qui sont des
  invariants du §6 (« fallbacks comptés »).

## Procédure : changer une valeur figée

1. Le ticket dit pourquoi le résultat **doit** changer : correction de F4, F15, etc.
2. Lancer `python tests/test_golden_walk_forward.py`, ce qui régénère
   `tests/golden_walk_forward_values.py` en environ 4 s, et `python tests/test_golden_gap.py`,
   qui régénère `tests/golden_gap_values.py` (prix troués). Versionner la sortie brute, sans
   retouche à la main.
3. Coller le `git diff` des valeurs figées dans le livrable, avec une explication pour chaque
   clé qui bouge. Aucune clé ne doit bouger sans explication.
4. Si une identité de `test_frozen_divergences_between_engines` ne tient plus, la mettre à jour
   dans le même commit, puisque c'est précisément l'écart corrigé.

## Limites des golden tests actuels

- Données synthétiques (6 actifs, 1 entrée tardive, aucun trou intérieur). Le `ffill` de A et de
  B n'y est pas exercé. **Amendement du 2026-12-22 fait** : `tests/test_golden_gap.py` (valeurs
  dans `tests/golden_gap_values.py`) ajoute des prix troués ; sous pandas 2, la perte du `ffill`
  de B n'est vue que par son test à la main (FutureWarning), pas par les valeurs figées.
- Une seule graine et un seul couple `window`/`step`. Tolérances : relative 1e-6, absolue 1e-9
  (poids : 1e-6). Un changement de version de CLARABEL ou de numpy peut demander une
  régénération à justifier.
