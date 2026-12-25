# ADR 0002 — Format des snapshots de prix

- **Statut : Accepté le 2026-12-22**
- Date : 2026-12-22 · Backlog : B-013 (P1) · Audit : F3
- Code : `portfolio_lab/data_store.py` · Garde-fou : `tests/test_data_store.py`

## Contexte

Les prix étaient retéléchargés à chaque run (F3). Or yfinance réajuste l'historique (dividendes,
splits) : un même code ne redonne pas les mêmes chiffres. L'invariant 4 des [principes](../principes.md) demande
que toute table publiée cite un snapshot de données daté.

## Décision

- **Prix** : un fichier Parquet (`pyarrow`) par snapshot, dans `data_cache/` (ignoré par git).
- **Manifest** : un JSON par snapshot dans `data/manifests/` (versionné), avec notamment les
  tickers, la période, la forme, les constituants utilisés et l'empreinte SHA-256.
- **Nom** : `<source>_<AAAA-MM-JJ>` (suffixe `-xxx` facultatif). Un nom n'est jamais réécrit avec
  un autre contenu.
- **Empreinte v1** : SHA-256 d'une forme canonique (préfixe `v1`, longueurs, noms de colonnes en
  UTF-8 dans l'ordre, dates en nanosecondes int64, valeurs float64 little-endian, un seul motif
  de NaN, `-0.0` ramené à `0.0`).

## Pourquoi hacher les valeurs

Les octets d'un Parquet peuvent changer avec la version de `pyarrow` à contenu égal. Et
`pd.util.hash_pandas_object` n'offre pas de garantie de stabilité entre pandas 2 (local) et 3.
Les types et l'unité des dates sont donc normalisés avant le hachage, et un test fige la valeur
d'une empreinte pour détecter toute dérive.

## Conséquences

- **Les Parquet doivent être sauvegardés hors git.** L'empreinte détecte une perte ou une
  altération, elle ne la répare pas : sans sauvegarde, un snapshot perdu l'est définitivement.
- **Un snapshot contient les prix bruts**, avant `clean_prices` : ce filtre regarde toute la période
  (B-039), et un titre écarté avant l'enregistrement serait perdu.
  *Note du 2026-12-23 : B-039 est corrigé, `clean_prices` n'écarte plus de titre. La règle reste
  valable : des trous remplis avant l'enregistrement ne se distingueraient plus de vrais prix.*
- Les métadonnées non hachées (fréquence, noms des axes) viennent du manifest, protégé par git.
- Deux sauvegardes simultanées du même nom ne sont pas protégées (usage mono-processus) ; la
  lecture lève ensuite.
- Changer la forme canonique impose une nouvelle version d'empreinte (`v2`) et de savoir
  toujours lire `v1`.

## Alternatives écartées

- **CSV dans git** : gonfle le dépôt, perd les types.
- **Hacher le fichier** : peut dépendre de la version de `pyarrow`.
- **`hash_pandas_object`** : peut dépendre de la version de pandas.
