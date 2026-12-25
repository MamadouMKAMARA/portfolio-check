"""B-034 : `RANDOM_SEED` et le seuil de dégénérescence ont une seule définition (config.py)."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

import portfolio_lab as pl

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "portfolio_lab" / "config.py"
SOURCES = sorted([*(ROOT / "portfolio_lab").rglob("*.py"),
                  *(ROOT / "outil").rglob("*.py")])


def _nodes(path: Path):
    return ast.walk(ast.parse(path.read_text(encoding="utf-8")))


def test_constants_values_and_reexports() -> None:
    assert pl.config.RANDOM_SEED == 42
    assert pl.config.DEGENERACY_THRESHOLD == 1.2
    assert pl.optimizers.RANDOM_SEED is pl.universe.RANDOM_SEED is pl.config.RANDOM_SEED
    assert "RANDOM_SEED" in pl.universe.__all__


def test_random_seed_is_assigned_only_in_config() -> None:
    # `is` ne suffit pas : CPython met en cache les petits entiers.
    assigned = [
        path for path in SOURCES for node in _nodes(path)
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if isinstance(target, ast.Name) and target.id == "RANDOM_SEED"
    ]
    assert assigned == [CONFIG]


def test_no_degeneracy_threshold_literal_outside_config() -> None:
    """Ni nombre 1.2, ni « 1.2 » écrit en dur dans un message."""
    text = re.compile(r"(?<![\d.])1\.2(?![\d.])")
    found = [
        f"{path.relative_to(ROOT)}:{node.lineno}"
        for path in SOURCES if path != CONFIG
        for node in _nodes(path)
        if isinstance(node, ast.Constant)
        and ((type(node.value) is float and node.value == 1.2)
             or (isinstance(node.value, str) and text.search(node.value)))
    ]
    assert found == []


@pytest.mark.parametrize("module", ["portfolio_lab.config", "outil.calculs"])
def test_importable_in_a_fresh_process(module) -> None:
    subprocess.run([sys.executable, "-c", f"import {module}"], cwd=ROOT, check=True)
