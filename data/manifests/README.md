Manifests des snapshots de prix (un JSON par snapshot, versionné), écrits par `portfolio_lab.data_store`.
Les Parquet correspondants sont dans `data_cache/` (hors git, à sauvegarder).

Chaque manifest note les actions, la période et l'empreinte SHA-256 des valeurs. L'empreinte porte sur les valeurs et non sur le
fichier, dont les octets peuvent changer avec la version de `pyarrow`. Si un cours a changé, le chargement échoue.
