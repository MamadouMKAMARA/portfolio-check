"""« Peut-on conclure ? » : verdict sur données simulées."""
from __future__ import annotations

import numpy as np
import pandas as pd

from outil.conclure import TITRES_EXCLUS, peut_on_conclure, preparer_prix, strategies_simples


def _pair(sr_gap: float, t: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    common = rng.normal(0, 0.01, t)
    idx = pd.bdate_range("2015-01-01", periods=t)
    a = pd.Series(common + rng.normal(0, 0.003, t) + sr_gap * 0.01, idx)
    b = pd.Series(common + rng.normal(0, 0.003, t), idx)
    return a, b


def test_ecart_nul_ne_peut_pas_conclure():
    out = peut_on_conclure(*_pair(0.0, 500))
    assert not out["can_conclude"]
    assert out["verdict_court"] == "on ne peut pas conclure"
    assert out["mde"] > abs(out["gap"])


def test_grand_ecart_long_peut_conclure():
    out = peut_on_conclure(*_pair(0.15, 3000))
    assert out["can_conclude"]
    assert out["verdict_court"] == "on peut conclure"
    assert len(out["limites"]) == 5


def test_strategies_simples():
    rng = np.random.default_rng(1)
    px = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.01, (300, 6)), axis=0),
                      index=pd.bdate_range("2020-01-01", periods=300))
    s = strategies_simples(px)
    assert len(s) == 3 and all(len(v) == 300 - 1 - 60 for v in s.values())


def test_preparer_prix_ecarte_les_cours_recopies_et_les_titres_trop_courts():
    # B-049 : AMCR et SW ont des cours plats, recopiés avant leur cotation américaine. Leur
    # volatilité presque nulle leur donnait un poids énorme dans « Inverse volatilité ».
    px = pd.DataFrame({"AAA": [1.0, np.nan, 3.0, 4.0], "AMCR": 5.0, "SW": 6.0,
                       "NEUF": [np.nan, np.nan, np.nan, 1.0]},
                      index=pd.bdate_range("2020-01-01", periods=4))
    out = preparer_prix(px, min_seances=3)
    assert list(out.columns) == ["AAA"]
    assert out["AAA"].tolist() == [1.0, 1.0, 3.0, 4.0]
    assert set(TITRES_EXCLUS) == {"AMCR", "SW"}
    preparer_prix(px[["AAA"]], min_seances=3)  # titres absents : pas d'erreur
