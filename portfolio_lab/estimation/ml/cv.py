"""Purged K-fold avec embargo (López de Prado, « Advances in Financial Machine Learning »,
2018, ch. 7) : validation croisée sans fuite quand l'étiquette d'une observation regarde `h`
observations dans le futur.

Les observations sont ordonnées dans le temps (positions 0..n−1). `t1[i]` est la position de la
dernière observation utilisée par l'étiquette de i (≥ i). Pour chaque bloc de test [a, b] :
  - purge : toute observation d'entraînement dont l'étiquette [i, t1[i]] touche [a, b] est retirée ;
  - purge après le test : les observations qui suivent b et que les étiquettes du test atteignent
    (jusqu'à `end = max t1[test]`) sont retirées ;
  - embargo : les `embargo` observations qui suivent `end` (la fin des étiquettes du test) sont
    retirées de l'entraînement.
"""

from __future__ import annotations

from typing import Iterator, Optional

import numpy as np


def purged_kfold_splits(n_obs: int, n_splits: int, *, label_horizon: int = 0,
                        t1: Optional[np.ndarray] = None,
                        embargo: int = 0) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Génère `(indices d'entraînement, indices de test)` pour `n_splits` blocs contigus.

    `label_horizon=h` équivaut à `t1[i] = min(i + h, n_obs − 1)` ; `t1` explicite l'emporte.
    """
    if n_splits < 2 or n_splits > n_obs:
        raise ValueError("n_splits doit être entre 2 et n_obs.")
    if embargo < 0 or label_horizon < 0:
        raise ValueError("embargo et label_horizon doivent être positifs ou nuls.")
    idx = np.arange(n_obs)
    if t1 is None:
        t1 = np.minimum(idx + label_horizon, n_obs - 1)
    t1 = np.asarray(t1)
    if t1.shape != (n_obs,) or (t1 < idx).any():
        raise ValueError("t1 doit avoir n_obs valeurs, chacune au moins égale à sa position.")
    for test in np.array_split(idx, n_splits):
        lo, hi = int(test[0]), int(test[-1])
        keep = ((idx < lo) | (idx > hi))
        keep &= ~((idx <= hi) & (t1 >= lo))              # purge : l'étiquette touche le test
        end = int(t1[test].max())                        # fin des étiquettes du test
        keep &= ~((idx > hi) & (idx <= end + embargo))   # purge après le test, puis embargo
        if not keep.any():
            raise ValueError("entraînement vide : embargo ou horizon d'étiquette trop long.")
        yield idx[keep], test
