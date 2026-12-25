# Snapshots des constituants S&P 500

Listes datées et versionnées des constituants, pour qu'un même snapshot donne le même univers
sur toute machine (B-014, finding F3). Lecture sans réseau :

```python
from portfolio_lab.data import get_sp500_constituents
constituents = get_sp500_constituents(snapshot="data/snapshots/sp500_constituents_2026-12-20.csv")
```

## Fichiers

| Fichier | Date de capture | Lignes | Source |
|---|---|---|---|
| `sp500_constituents_2026-12-20.csv` | 2026-12-20 | 503 tickers, 11 secteurs GICS | [Wikipédia, *List of S&P 500 companies*](https://en.wikipedia.org/wiki/List_of_S%26P_500_companies), tableau 1 (colonnes `Symbol`, `GICS Sector`) |

503 lignes pour 500 sociétés : certaines ont plusieurs classes d'actions (ex. `GOOGL`/`GOOG`).

## Format

- CSV UTF-8, fins de ligne `\n`, en-tête `ticker,sector`, une ligne par ticker, triée par ticker.
- Tickers à la forme Yahoo Finance : le point devient un tiret (`BRK.B` → `BRK-B`, `BF.B` → `BF-B`).
- Écrit par `portfolio_lab.data.save_constituents_snapshot` (écriture déterministe) ; la lecture
  refuse un fichier invalide (doublon, secteur vide, colonnes inattendues) au lieu de le corriger.

## Régénérer (manuel, avec réseau)

Le scraping de Wikipédia est fragile : la régénération reste manuelle et ne fait jamais partie
de la suite de tests (qui est hors ligne). Depuis la racine du dépôt :

```bash
python -c "import datetime as dt; from portfolio_lab.data import get_sp500_constituents, save_constituents_snapshot; df = get_sp500_constituents(); assert len(df) >= 490, f'{len(df)} lignes : repli de 18 tickers ?'; print(save_constituents_snapshot(df, f'data/snapshots/sp500_constituents_{dt.date.today():%Y-%m-%d}.csv'), len(df))"
```

L'assertion empêche d'enregistrer la liste de repli codée en dur (18 tickers) si Wikipédia est
inaccessible. Ne jamais écraser un snapshot existant : un nouveau snapshot = un nouveau fichier
daté, cité tel quel par les tables qui l'utilisent (invariant 4 de `docs/principes.md`).

## ⚠ Biais de survivance

Un snapshot fige la composition **du jour de capture**, pas celle de chaque date passée. Un
backtest sur ces tickers ignore les sociétés sorties de l'indice : les comparaisons relatives
entre stratégies restent valides, les niveaux absolus sont optimistes (`docs/principes.md` §2). Le
snapshot rend l'univers reproductible ; il ne le rend pas point-in-time.
