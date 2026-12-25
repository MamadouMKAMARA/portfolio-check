# Méthode — comment une méthode est évaluée

> Le protocole suivi avant de publier un chiffre, le déroulement d'une évaluation et les tests.

## 1. Protocole d'expérimentation

Pour tout benchmark destiné à être *publié* (README, article, démo) :

1. **Pré-enregistrement** : hypothèse + métrique + période + univers déclarés avant le run.
2. **Une variable à la fois**, données identiques entre variantes.
3. **Split calibration/évaluation** disjoint si des hyperparamètres sont ajustés (leçon F8).
4. **Compter les essais** : n variantes testées ⇒ le rapport le dit.
5. **Publier les négatifs** : un IC ≈ 0 ou un modèle battu par 1/N est un résultat, consigné avec
   le même soin que les positifs (c'est la marque de fabrique du projet).

## 2. Déroulement d'une évaluation (workflow de recherche)

```
constituants S&P 500  ──►  univers (Strategy)  ──►  prix ajustés (yfinance)  ──►  rendements
        │                                                                            │
        │                                                       μ̂ = mean_estimator.estimate
        │                                                       Σ̂ = cov_estimator.estimate
        │                                                                            │
        │                                              annualisation (×ppy, i.i.d.)  │
        ▼                                                                            ▼
   évaluation                                                         optimiseur.solve(μ,Σ,…)
   ├─ μ : mean_eval (IC, hit-rate)                                            │
   └─ Σ : cov_eval (loglik, conditionnement)                                 ▼
                                                          backtest walk-forward OOS (coûts, rf)
                                                                              │
                                                                              ▼
                                              métriques (Sharpe net, Sortino, MaxDD, turnover…)
```

### 2.1 Backtest hors échantillon (anti look-ahead)

`backtest.py` découpe l'historique en fenêtres glissantes (estimation `estimation_window` →
détention `holding_period`), ré-optimise à chaque pas, applique des coûts de transaction sur le
turnover, et compare à un benchmark 1/N **qui paie aussi ses coûts**.

**Points de correction (audit) intégrés :**
- **Sharpe net du taux sans risque** : `Sharpe = (CAGR − r_f) / vol`.
- **Coûts symétriques** : la stratégie *et* le benchmark 1/N sont taxés sur leur turnover.
- **Fallback visible** : un `max_sharpe` infaisable (aucun excès de rendement positif sur la
  fenêtre) bascule en equal-weight **compté** (`Fallback count`), jamais silencieux.
- **Anti look-ahead** : la sélection des actifs disponibles se fait **par fenêtre** (pas de
  `dropna` global qui présupposerait les survivants) et **sur la fenêtre d'estimation seule**. Un
  rendement manquant pendant la détention vaut 0 et se compte dans `history["missing_test"]` ; les
  évaluations de μ et Σ mesurent sur les seuls actifs entièrement observés.

> **Préparation des prix.** `clean_prices` (`data.py`) trie les dates et remplit chaque trou par le
> dernier prix connu ; il n'écarte aucun titre selon ses données futures (B-039). Un titre introduit
> plus tard reste vide avant sa première cotation, et le moteur l'utilise dès qu'il a une fenêtre
> d'estimation complète. L'ancienne règle, qui regarde toute la période, reste disponible pour
> l'exploration **en échantillon** sous le nom `clean_prices_in_sample`.

> **Limite existante — actif radié.** Depuis des prix, le `ffill` garde un actif radié dans
> l'univers **indéfiniment**, à 0 % : c'est optimiste pour une faillite, et comme sa variance
> estimée baisse, min-variance et inverse-vol peuvent le surpondérer. Avant B-039, `clean_prices`
> masquait souvent ce cas, mais grâce au futur (mesure : `docs/recalculs/mesure_titre_radie.py`).

> **Limite résiduelle assumée — biais de survivance.** L'univers vient de la composition
> **actuelle** du S&P 500 (`get_sp500_constituents`). Une correction *point-in-time* nécessite des
> données externes (CRSP/Norgate) et reste **hors périmètre**. De plus, `TopN` échantillonne par
> **ordre alphabétique du ticker** (PAS par capitalisation — voir l'alias `FirstNAlphabetical`).

```python
import portfolio_lab as pl
from portfolio_lab.backtest import WalkForwardBacktestConfig

cfg = pl.ExperimentConfig(
    universe=pl.StratifiedBySector(60),
    cov_estimator=pl.LedoitWolfCovariance(),
    objective="max_sharpe", optimizer=pl.CVXPYOptimizer(),
    w_max=0.10, risk_free_annual=0.04,
)
prices = pl.clean_prices(pl.download_prices(
    cfg.universe.select(pl.get_sp500_constituents()), "2012-01-01", "2025-12-31"))
res = pl.run_walk_forward(prices, cfg,
        backtest_config=WalkForwardBacktestConfig(estimation_window=252, holding_period=21,
                                                  transaction_cost_bps=10.0, risk_free_annual=0.04))
print(res.metrics)
```

## 3. Tests

```bash
python -m pytest           # suite complète, réseau bloqué
python test_pipeline.py    # smoke test, données synthétiques
```

La CI rejoue les deux avec ruff à chaque pull request et sur `main`. La suite couvre aussi les valeurs figées
des moteurs, l'absence de regard vers le futur et le script de recalcul. `test_pipeline.py` valide : estimateurs PSD, convergence des optimiseurs, adaptateur backtest, moteur de
benchmarking, split passé/futur, nouveaux estimateurs (EWMA-Mean, IEWMA, RollingMean, PCAFactor),
modules `cov_eval` / `mean_eval`, et les 5 formulations de `markowitz.py`.
