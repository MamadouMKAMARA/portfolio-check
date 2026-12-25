# Le code, module par module

> Un paragraphe par module : rôle, API clé, points d'attention (⚠).
> Les codes `B-0xx` et `F1` à `F17`, ici et dans le code, sont les numéros d'un suivi de travail non publié.

## Exemple

Sans Internet, sur des cours inventés : les chiffres ne disent rien du marché.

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

## Package `portfolio_lab/`

### Couche données
- **`data.py`** — Constituants S&P 500 (scraping Wikipédia, fallback 18 tickers), prix
  ajustés yfinance (`download_prices`), nettoyage causal (`clean_prices` : tri, `ffill`), générateur
  synthétique GBM corrélé par secteur (`make_synthetic_prices`, usage plomberie uniquement).
  ⚠ `clean_prices_in_sample` (seuil 5 % de NaN) filtre sur toute la période fournie : réservé à
  `run_experiment` et à l'exploration, jamais dans un backtest (B-039).
  ⚠ `download_prices` ne persiste rien (figer via `data_store`).
- **`data_store.py`** — Snapshots de prix datés (B-013) : `save_snapshot`, `load_snapshot`
  (vérifie l'empreinte, `SnapshotIntegrityError`), `list_snapshots`, `prices_sha256`, `Manifest`.
  Parquet dans `data_cache/` (hors git, à sauvegarder), manifest dans `data/manifests/`
  ([ADR 0002](adr/0002-format-snapshot.md)). ⚠ Les notebooks ne l'utilisent pas encore.
- **`returns.py`** — `compute_returns(prices, "simple"|"log")`, panel rectangulaire
  (`dropna how="any"`) pour l'in-sample ; `drop="all"` garde les NaN par titre, pour le hors
  échantillon (B-039). Même règle que `build_compute_returns_fn` de `backtest_adapter`.
- **`frequencies.py`** — ppy {252, 52, 12, 1}, resampling (`"W-FRI"`, `"ME"`, `"YE"`),
  `annualize` (×k, hypothèse i.i.d.). Source de vérité unique des conventions temporelles.
  ⚠ Alias pandas ≥ 2.2 requis (F6).

### Couche recherche
- **`universe.py`** — Sélecteurs Strategy : `AllUniverse`, `TopN` (⚠ ordre alphabétique,
  alias honnête `FirstNAlphabetical`), `RandomN`, `StratifiedBySector`. Seed = 42.
- **`estimators.py`** — 6 μ (Sample, JamesStein, EWMA λ=0.94, Rolling 63j, PCAFactor,
  BlackLitterman He-Litterman) + 7 Σ (Empirical, Rolling, EWMA, IEWMA à deux demi-vies, 63 j / 125 j d'après l'article, LedoitWolf,
  OAS, ConstantCorrelation). Tout par période ; EWMA/IEWMA PSD par Gram ; `demean=False` par
  défaut (convention RiskMetrics). BL : mcap manquante signalée par un `UserWarning` (F11 corrigé, B-026).
- **`optimizers.py`** — Interface `Optimizer.solve` (grandeurs annualisées). Familles :
  Markowitz (AnalyticLagrangian formes fermées ; CVXPY/CLARABEL avec reformulation convexe
  max-Sharpe ; SLSQP ; DifferentialEvolution N≲30) et baselines risque (EqualWeight, Random
  Dirichlet, InverseVol, RiskParity, MaxDiversification, HRP ; pour HRP, `w_max` est appliqué après coup et déforme l'allocation : 0,1/0,1/0,4/0,4 devient 0,2/0,2/0,3/0,3 à 0,3) qui respectent w_max via
  `_cap_and_renormalize` ; plus CVaR par programme linéaire sur scénarios (B-041, hors moteurs, w_max en borne du programme). `max_sharpe` avec ventes à découvert borné à [−w_max, w_max] (B-022) ; SLSQP non
  convergé → `RuntimeError` (B-024). ⚠
  `objective` en chaînes magiques.
- **`markowitz.py`** — Markowitz++ : `ConstraintSet`/`PenaltySet` déclaratifs,
  `MarkowitzPlusPlus` (QP/SOCP unifié, suit `w_prev`), `make_variant` (5 formulations),
  `markowitz_walk_forward` (façade du moteur partagé : levier, coûts cumulés, replis dans la
  colonne `fallback` de l'historique, métrique « Fallback count »), `calibrate_markowitzpp`
  (montée de coordonnées ±25/−20 % sur les rendements strictement antérieurs à `split_date`,
  obligatoire ; rend un `CalibrationResult` : pénalités, score EN échantillon, historique et
  tableau {défaut, calibré} × {calibration, évaluation}, avec les colonnes « Replis » et
  « Manquants », B-023), `weight_sensitivity`.
  ⚠ Hors interface `Optimizer` ; importe des privés de backtest.
- **`frontier.py`** — Frontière efficiente par grille de `target_return`.
  Bornes robustes si tous μ < 0 (B-027).

### Couche évaluation
- **`walk_forward.py`** — Moteur OOS partagé ([ADR 0001](adr/0001-moteur-walk-forward-unique.md)) :
  `iter_windows` (fenêtres et sélection d'actifs) et `run_windows` (poids, turnover, coûts, NAV,
  historique). Sélection sur l'estimation seule ; un rendement manquant en détention vaut 0 et se
  compte dans `missing_test` (B-021). Aucune interception d'erreur : replis, normalisation et métriques appartiennent aux
  façades. « Average turnover » a la même définition dans les deux façades (par rebalancement).
  Entre deux rebalancements les quantités sont fixes : les poids dérivent, la rotation et
  `weights_fn(train, prev)` se réfèrent aux poids dérivés ; `weights_history` garde les cibles
  (B-056).
- **`backtest.py`** — Façade walk-forward OOS générique (module de cours) : fenêtres estimation/détention, coûts symétriques stratégie ET benchmark 1/N,
  fallback compté, Sharpe net de rf, `performance_summary`. ⚠ Depuis des prix, le `ffill` garde un
  actif radié indéfiniment, à 0 %.
- **`backtest_adapter.py`** — Pont `ExperimentConfig` → backtest : fabrique
  `optimize_weights_fn` (estime par période, annualise, résout) et `compute_returns_fn`
  NaN-tolérante. rf du backtest non fixé (`None`) → repris de la config.
- **`cov_eval.py`** — Qualité de Σ hors échantillon : log-vraisemblance gaussienne,
  RMSE/MAE/Frobenius vs covariance réalisée, erreur de prévision de vol, conditionnement,
  stabilité temporelle, `regime_split` crise/hors-crise (quantile 75 % de vol). `_iter_windows`
  (`iter_windows` avec 2 observations de test au moins) sert aussi à mean_eval. L'estimateur reçoit
  tous les actifs du train ; la mesure porte sur ceux entièrement observés dans le test.
  `condition_number` signale une matrice non PSD (B-028). ⚠ Titre figé : `ConstantCorrelationCovariance` lève `ValueError` (B-046).
- **`mean_eval.py`** — Qualité prédictive de μ : RMSE/MAE/WMAPE, Pearson, **IC de
  Spearman** (métrique clé), hit-rate, sensibilité à la fenêtre. Cible = moyenne réalisée sur la
  fenêtre de test.
- **`metrics.py`** — Sortino, Calmar, VaR/CVaR historiques, `tail_metrics` (+ skew/kurtosis).

### Couche orchestration
- **`config.py`** — `ExperimentConfig` : tous les leviers, défauts via `resolved()`
  (TopN(50), EmpiricalCovariance, SampleMean, CVXPY).
- **`experiment.py`** — Pipeline in-sample complet → `ExperimentResult.summary()`
  (Sharpe, Herfindahl…). In-sample assumé (l'OOS est ailleurs).
- **`benchmarking.py`** — Moteur des notebooks : `run_oos_benchmark` (variantes sur mêmes
  prix), `metrics_table`, `tail_metrics_table`, `weight_stability`, `allocate` (euros),
  `train_test_split_evaluation` (poids qui dérivent, sans rééquilibrage, B-060 ; ⚠ actifs disparus → rendement 0, signalés par un `UserWarning`, B-029).
- **`reporting.py`** — `RunReport` : rapport Markdown horodaté autoportant (paramètres
  effectifs vs demandés, tables, figures PNG, contrôles de santé automatiques : dégénérescence
  N×w_max > 1.2, fallbacks, univers effectif). Export PDF via pandoc si présent.
- **`simulation.py`** (B-045) — `simulate_portfolio` : bootstrap par blocs circulaires de dates entières,
  détention selon `walk_forward` ; `SimulationResult.summary` (richesse, perte maximale, VaR, CVaR et erreur de
  simulation). ⚠ Moyenne passée retirée par défaut (`recenter=True`) ; ce n'est pas une prévision.
- **`stress.py`** (B-045) — `replay` et `replay_crises` (périodes passées, par `run_windows`), `stress_covariance`
  et `shock_table` (volatilités multipliées, corrélations vers 1). ⚠ Donner des prix bruts : un trou est une erreur,
  et `clean_prices` le cacherait.
- **`plotting.py`** — Visualisations in-sample (matplotlib).

- **`estimation/ml/cv.py`** (B-050) — `purged_kfold_splits` : K-fold purgé avec embargo (López de Prado 2018, ch. 7).
- **`estimation/ml/features.py`** (import explicite : `from portfolio_lab.estimation.ml import features` ;
  `build_ml_dataset` exige `returns.index == prices.index[1:]`) — Feature engineering cross-sectionnel anti-leakage
  (shift(1) systématique) : momentum skip-1-month, vols réalisées, distances MA/52w-high, RSI,
  drawdown, volume relatif ; z-scores globaux/sectoriels/rangs ; `build_ml_dataset` (X, y à
  horizon 21 j) ; `check_no_leakage` (test de falsification) ; `feature_ic_analysis` (IC/ICIR/t-stat
  par feature). Testé par `tests/test_ml_features.py`. Fenêtre par défaut : 274 rendements
  (`MIN_ESTIMATION_WINDOW`, pour `mom_12m`) ; une variable sans historique reste NaN, avec un avertissement ; son compagnon **`ml_model.py` (MLMeanEstimator) est absent du repo** (F1, B-030).

## Hors package

- **`test_pipeline.py`** — Smoke test séquentiel hors-ligne : PSD, budget, w_max,
  régressions d'audit (Sharpe net de rf, coûts 1/N, fallback exposé), nouveaux estimateurs,
  5 formulations Markowitz++. Script à `assert`, en complément de `tests/` (pytest).
- **`scripts/recalcul_readme.py`** (B-048) — Recalcule hors ligne les chiffres du README depuis un snapshot
  de prix bruts, avant et après B-039. S'arrête si un titre est absent plus de 20 séances (B-047). Ne modifie pas le README.
- **`scripts/exemple_stress.py`** (B-045) — Exemple de simulation et de tests de crise sur les snapshots locaux.
- **`scripts/etude_sigma_french.py`** (B-058) — Étude Σ sur les secteurs de Kenneth French : `importer` (zips → snapshots) et
  `calculer` (poids, volatilité, rotation avec dérive, bootstrap, verdicts ; `--comparer` vérifie un rejeu). Réutilise
  `iter_windows`, les estimateurs et `CVXPYOptimizer`, mais sa propre détention, écrite avant que le moteur fasse dériver les poids (B-056) ; ses colonnes « moteur » sont calculées à part, à poids constants.
  **`scripts/diagnostic_sigma_french.py`** : constats après coup. **`scripts/figure_sigma_french.py`** : la figure.
  Page : [`etudes/sigma_french.md`](etudes/sigma_french.md). Tests : `tests/test_etude_sigma_french.py`.

## `outil/` (Portfolio Check, l'outil web)

- **`calculs.py`** — réglages, refus, préparation des cours, appel du moteur, mise en forme. **`crises.py`** — page « Crises » :
  simulation par blocs, crises rejouées, chocs (`stress_*`, B-045). **`conclure.py`** — page « Peut-on conclure ? » : trois méthodes
  simples, écart de Sharpe et verdict (B-049). **`precalculer.py`** — écrit les résultats fournis (`web/donnees/`).
  **`travail.py`**, **`serveur.py`** — calcul en tâche de fond et API locale. **`web/`** — pages HTML, CSS et JS.
  Guide : [`outil/README.md`](../outil/README.md). Tests : `test_outil.py`, `test_outil_crises.py`, `test_conclure.py`.
