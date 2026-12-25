"""Paquet `portfolio_lab/__init__.py` (test_pipeline.py §1)."""

from __future__ import annotations

import portfolio_lab as pl


def test_import_and_version() -> None:
    assert isinstance(pl.__version__, str) and pl.__version__
