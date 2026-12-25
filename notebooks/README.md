# Notebooks de comparaison

## Les 3 notebooks de benchmark

Chaque notebook suit la même trame : **question → hypothèse → variables contrôlées → backtest OOS
→ tables → visualisations → interprétation → exemple concret (100 000 €) → décision**. Une cellule
finale écrit un **rapport horodaté** dans `results/` (cf. *Journalisation*).

| Notebook | Dimension étudiée | Reste figé sur |
|----------|-------------------|----------------|
| `covariance.ipynb` | estimateur de **Σ** (Empirical, Rolling, EWMA, IEWMA, Ledoit-Wolf, OAS, Constant-Corr) — axes *statistique* (`cov_eval`) **et** *portefeuille* | μ = SampleMean ; objectif `min_variance` puis `max_sharpe` |
| `return.ipynb` | estimateur de **μ** (SampleMean, RollingMean, EWMAMean, JamesStein, PCAFactor) — axes *prédictif* (`mean_eval`, IC) **et** *portefeuille* | Σ = Ledoit-Wolf ; objectif `max_sharpe` |
| `markowitz.ipynb` | **formulation** (Standard, Linéaire, Opérationnelle, Robuste, Markowitz++) + calibration + analyse par régime | μ, Σ fixés ; univers fixé |

> ⚠️ **Garde-fou de dégénérescence.** Avec un plafond `w_max`, l'espace admissible
> `{w : Σw=1, 0≤w≤w_max}` se réduit à l'équipondéré dès que **N × w_max ≈ 1** : tous les objectifs
> donnent alors le même portefeuille. Visez **N × w_max ≥ 2** (idéalement ≥ 3). `RunReport` le
> vérifie automatiquement.

### Mode hors-ligne

Chaque notebook expose `USE_SYNTHETIC` en tête. `True` génère des prix synthétiques (GBM corrélé
par secteur) pour tourner **sans réseau** (CI / démo) ; `False` (défaut) télécharge yfinance.

## Installation

```bash
pip install -r requirements.txt
# ou, comme paquet (pyproject.toml) : pip install -e ".[wiki]"   (extras : wiki, notebooks, dev)
# depuis la racine du projet :
python -c "import portfolio_lab as pl; print(pl.__version__)"   # -> 2.0.0
```

Les notebooks ajoutent eux-mêmes la racine au `sys.path` ; lancez `jupyter lab` depuis la
racine **ou** depuis `notebooks/` (le chemin est géré dans la première cellule).
