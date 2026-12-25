# Données et rapports de calcul

> Comment figer des cours, les recharger à l'identique, et garder la trace de chaque calcul.

## Journalisation des runs (`results/`)

À chaque exécution complète d'un notebook, la cellule finale crée un rapport Markdown horodaté
dans `results/` via `portfolio_lab.reporting.RunReport` :

- **paramètres réellement utilisés** (période demandée *et* couverte, univers demandé *et*
  effectif, fenêtres, coûts, rf, estimateurs μ/Σ, objectif, w_max) ;
- **tables de résultats** déjà calculées + figures optionnelles ;
- **contrôles de santé automatiques** : univers effectif < demandé, **dégénérescence N×w_max**,
  fallbacks `max_sharpe`.

```python
from portfolio_lab.reporting import RunReport
rep = RunReport("return", results_dir="results")
rep.capture(prices=prices, selector=SELECTOR, period=(START, END),
            bt_cfg=BT_CFG, base_config=base, mean_estimators=mean_estimators)
rep.add_results(res, columns=cols_perf)
print(rep.save())                 # -> results/return__AAAA-MM-JJ_HHMMSS.md
```

`results/` est **non versionné** (cf. `.gitignore`) : ce sont des artefacts régénérables.

### Figer les données : snapshots de prix datés

Pour qu'une table publiée reste régénérable, enregistrer les prix une fois, les recharger ensuite,
et citer le snapshot dans le rapport (à lancer depuis la racine du dépôt) :

```python
import portfolio_lab as pl

raw = pl.download_prices(["AAPL", "MSFT"], "2020-01-01", "2025-12-31")
pl.save_snapshot(raw, "yfinance_2026-12-22", source="yfinance")   # prix BRUTS

# plus tard, sans réseau : mêmes prix, empreinte vérifiée, puis nettoyage
prices = pl.clean_prices(pl.load_snapshot("yfinance_2026-12-22"))
manifest = next(m for m in pl.list_snapshots() if m.name == "yfinance_2026-12-22")
pl.RunReport("return").capture(prices=prices, snapshot=manifest).save()
```

Enregistrer les prix **bruts** : un trou rempli avant l'enregistrement ne se distinguerait plus d'un
vrai prix. Si le nettoyage modifie les prix, le rapport indique « Prix du run = snapshot cité : non ».

Le manifest (`data/manifests/`) se committe ; le Parquet (`data_cache/`) est ignoré par git et
doit être **sauvegardé ailleurs** ([ADR 0002](adr/0002-format-snapshot.md)).
