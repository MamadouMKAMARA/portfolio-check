"""`portfolio_lab/universe.py` (test_pipeline.py §8e et sélection de la §4)."""

from __future__ import annotations

import portfolio_lab as pl


def test_first_n_alphabetical_is_top_n(constituents) -> None:
    """§8e : TopN = ordre natif de la source, et alias cohérent."""
    assert pl.FirstNAlphabetical is pl.TopN
    assert pl.TopN(3).select(constituents) == list(constituents.index[:3])


def test_stratified_by_sector_size(constituents) -> None:
    """§4 : StratifiedBySector(20) donne 20 actifs (« N actifs » du résumé)."""
    selected = pl.StratifiedBySector(20).select(constituents)
    assert len(selected) == 20 and len(set(selected)) == 20
    assert set(selected) <= set(constituents.index)
