# Architecture technique — PortfolioLab

> Décrit **comment** le système est construit : couches, contrats, conventions d'implémentation,
> et l'architecture cible. Référence module par module : [`modules.md`](modules.md).

---

## 1. Architecture actuelle (v2.0.0)

### 1.1 Couches et règles de dépendance

```
présentation   notebooks/ · outil/ (pages web → calculs.py, crises.py, conclure.py)
                    │ imports autorisés vers le bas seulement
orchestration  benchmarking · experiment · backtest_adapter · reporting
recherche      universe · estimators · optimizers · markowitz · frontier
évaluation     walk_forward · backtest · cov_eval · mean_eval · metrics
données        data · data_store · returns · frequencies
```

**Règles en vigueur (à préserver) :**
- Le package ne lit jamais le disque en dehors de `data.py`, `data_store.py` et `reporting.py`.
- Les scripts/notebooks sont minces : ils configurent et délèguent.
- Les pages web (`outil/web/`) ne calculent rien : les appels à `portfolio_lab` sont dans `outil/*.py`.
- Une expérience = un `ExperimentConfig` ; variantes par `dataclasses.replace`.

### 1.2 Contrats centraux (interfaces Strategy)

| Contrat | Signature | Implémentations |
|---|---|---|
| `UniverseSelector` | `select(constituents) -> list[str]` | All, TopN(=FirstNAlphabetical), RandomN, StratifiedBySector |
| `MeanEstimator` | `estimate(returns T×N) -> (N,)` **par période** | Sample, JamesStein, EWMA, Rolling, PCAFactor, BlackLitterman |
| `CovarianceEstimator` | `estimate(returns) -> DataFrame N×N` **par période** | Empirical, Rolling, EWMA, IEWMA, LedoitWolf, OAS, ConstantCorrelation |
| `Optimizer` | `solve(mu, Sigma, *, objective, rf, long_only, w_max, risk_aversion, mu_target) -> (N,)` — μ, Σ, rf **annualisés** | AnalyticLagrangian, CVXPY, Scipy, DiffEvolution + 5 baselines risque |
| `MarkowitzPlusPlus` | `solve(mu, Sigma, *, rf, w_prev, mu_uncertainty)` — **hors hiérarchie Optimizer** (dette connue) | 5 variantes via `make_variant` |

**Convention d'unités (invariant n° 1)** : estimateurs par période → annualisation ×ppy en un seul
point (adaptateur/harnais) → `solve()` reçoit de l'annualisé. Jamais de double annualisation.

### 1.3 Dettes techniques connues

1. Moteur walk-forward unifié (`walk_forward.py`, ADR 0001) ; les façades gardent chacune leurs
   métriques et leur politique de repli.
2. `objective` = chaîne magique dispatchée par if/elif dans chaque optimiseur.
3. `MarkowitzPlusPlus` hors interface `Optimizer` (inutilisable dans `ExperimentConfig`).
4. ~~Pas de packaging, tests en script, pas de CI, pas de git~~ : réglé en P0 et P1. Les notebooks
   gardent un `sys.path.insert`.
5. Snapshots de prix disponibles (`data_store`, ADR 0002) mais pas encore utilisés par les
   notebooks (reproductibilité externe non garantie pour leurs runs).
6. `estimation/ml/features.py` sans modèle consommateur : `ml_model.py` manquant (B-030).

## 2. Choix techniques

| Sujet | Décision | Statut |
|---|---|---|
| Solveur convexe | CVXPY + CLARABEL épinglé | ✅ Acté (reproductibilité) |
| Config d'expérience | dataclass `ExperimentConfig` (+ `replace`) | ✅ Acté |
| Format de snapshot | Parquet (`data_cache/`) + manifest JSON (`data/manifests/`) | ✅ Acté ([ADR 0002](adr/0002-format-snapshot.md)) |
| Framework de tests | pytest + golden tests | ✅ Acté (P1) |
| Moteur OOS unique | `walk_forward.py`, façades `backtest` / `markowitz` / évaluations | ✅ Acté ([ADR 0001](adr/0001-moteur-walk-forward-unique.md)) |

## 3. Contraintes non fonctionnelles

- **Hors-ligne d'abord** : tout test/CI tourne sans réseau (synthétique + fixtures + snapshots).
- **Un backtest de référence < 2 min** sur laptop (sinon paralléliser via joblib).
- **Déterminisme** : seed + solveur + snapshot ⇒ résultat bit-à-bit identique.

## 4. Présentation et arborescence commentée

Plateforme **modulaire** de recherche en optimisation de portefeuille, construite sur la
théorie moderne (Markowitz) et conçue pour le **benchmarking reproductible hors échantillon**
sur l'univers S&P 500.

Le projet sépare proprement trois préoccupations : (1) **estimer** les ingrédients de Markowitz
(rendement espéré μ, covariance Σ), (2) **optimiser** un portefeuille sous contraintes, (3)
**évaluer** le tout *hors échantillon* (walk-forward) avec des métriques honnêtes. Chaque famille
de choix suit le **patron Strategy** : ajouter une méthode = ajouter une classe.

```
portfolio_lab/
├── portfolio_lab/                # le package importable
│   ├── __init__.py               # API publique (tout est ré-exporté ici)
│   ├── config.py                 # ExperimentConfig : tous les leviers en un dataclass
│   ├── data.py                   # constituants S&P 500, download yfinance, nettoyage causal,
│   │                             #   + make_synthetic_prices (mode hors-ligne / CI)
│   ├── data_store.py             # snapshots de prix datés (Parquet + manifest SHA-256)
│   ├── frequencies.py            # daily/weekly/monthly : resampling & annualisation
│   ├── returns.py                # rendements simples / log
│   ├── universe.py               # SÉLECTEURS d'univers (Strategy) :
│   │                             #   AllUniverse, TopN (=FirstNAlphabetical), RandomN,
│   │                             #   StratifiedBySector
│   ├── estimators.py             # ESTIMATEURS (Strategy) :
│   │                             #   μ : SampleMean, JamesSteinMean, EWMAMean,
│   │                             #       RollingMean, PCAFactorMean, BlackLittermanMean
│   │                             #   Σ : Empirical, Rolling, EWMA, IEWMA, LedoitWolf,
│   │                             #       OAS, ConstantCorrelation
│   ├── optimizers.py             # OPTIMISEURS (Strategy) :
│   │                             #   AnalyticLagrangian, CVXPY, Scipy(SLSQP),
│   │                             #   DifferentialEvolution + baselines de risque
│   │                             #   (EqualWeight, InverseVolatility, RiskParity,
│   │                             #    MaxDiversification)
│   ├── markowitz.py              # Benchmark INSTITUTIONNEL : ConstraintSet/PenaltySet,
│   │                             #   MarkowitzPlusPlus (QP/SOCP unifié), make_variant,
│   │                             #   façade walk-forward, calibration, sensibilité
│   ├── frontier.py               # frontière efficiente (target_return sur une grille)
│   ├── experiment.py             # run_experiment(config) -> ExperimentResult (IN-sample)
│   ├── estimation/ml/features.py # features ML cross-sectionnelles (B-031)
│   ├── walk_forward.py           # moteur walk-forward partagé (fenêtres + boucle portefeuille)
│   ├── backtest.py               # backtest walk-forward OOS (Sharpe net de rf, coûts
│   │                             #   symétriques, fallback compté, anti look-ahead)
│   ├── backtest_adapter.py       # PONT ExperimentConfig → backtest.walk_forward_backtest
│   ├── benchmarking.py           # moteur partagé des notebooks (run_oos_benchmark, tables)
│   ├── cov_eval.py               # évaluation STATISTIQUE de Σ (loglik, RMSE, conditionnement,
│   │                             #   stabilité, régime crise/hors-crise) — hors échantillon
│   ├── mean_eval.py              # évaluation PRÉDICTIVE de μ (IC de Spearman, hit-rate…)
│   ├── metrics.py                # Sortino, Calmar, VaR, CVaR, tail_metrics
│   ├── plotting.py               # visualisations in-sample
│   └── reporting.py              # RunReport : journalise chaque run dans results/ (Markdown
│                                 #   horodaté + paramètres + contrôles de santé)
├── notebooks/
│   ├── covariance.ipynb          # benchmark des estimateurs de Σ (2 axes : statistique + portef.)
│   ├── markowitz.ipynb           # 5 formulations de Markowitz (standard→++), calibration, régimes
│   ├── return.ipynb              # benchmark des estimateurs de μ (IC, robustesse, impact portef.)
│   ├── test2.py                  # validation croisée pypfopt ↔ portfolio_lab
│   │                             #   (Mean-Variance, Ledoit-Wolf, Black-Litterman)
│   └── results/                  # rapports de run générés (NON versionnés, cf. .gitignore)
├── outil/                        # Portfolio Check, l'outil web (voir outil/README.md)
├── scripts/recalcul_readme.py    # recalcul des chiffres du README depuis un snapshot (B-048)
├── scripts/etude_sigma_french.py # étude Σ sur les secteurs de Kenneth French (+ diagnostic, figure)
├── data/                         # constituants datés + manifests des snapshots de prix
├── docs/                         # résultats, études, architecture, principes, décisions (ADR)
├── tests/                        # suite pytest (hors ligne : réseau bloqué)
├── test_pipeline.py              # smoke test de bout en bout (hors-ligne, synthétique)
├── requirements.txt
└── README.md
```

### 4.1 Principe de conception

Le **patron Strategy** est appliqué à chaque famille de choix (univers, estimateur μ, estimateur
Σ, optimiseur). `ExperimentConfig` centralise tous les leviers : **une expérience = un objet**.

**Rigueur expérimentale.** Tous les benchmarks partent d'**un** `base_config` et de **données
uniques**, et ne font varier **qu'une dimension à la fois** via `dataclasses.replace`. Tout le
reste (univers, fréquence, fenêtres, coûts) est donc contrôlé par construction.

**Conventions d'unités.** Les estimateurs renvoient des grandeurs **par période** ;
l'annualisation (×`periods_per_year`, hypothèse i.i.d.) est faite **une seule fois**, juste avant
l'optimiseur (`backtest_adapter` / `experiment`). μ, Σ, rf entrent **annualisés** dans `solve()`.
