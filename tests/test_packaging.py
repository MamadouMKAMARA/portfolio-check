"""pyproject.toml (B-010) : paquet installable, config ruff du CI, cohérence avec requirements.txt."""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

import portfolio_lab

ROOT = Path(__file__).resolve().parents[1]
CI_RULES = ["E4", "E7", "E9", "F"]


@pytest.fixture(scope="module")
def pyproject() -> dict:
    # tomllib : Python ≥ 3.11. Le projet annonce ≥ 3.10 (pyproject.toml, docs/conventions.md) :
    # sous 3.10, seuls les tests qui lisent pyproject.toml sautent, la collecte continue (T-046).
    tomllib = pytest.importorskip("tomllib", reason="tomllib absent (Python < 3.11)")
    with (ROOT / "pyproject.toml").open("rb") as fh:
        return tomllib.load(fh)


def _requirements() -> set[str]:
    """Lignes de requirements.txt sans commentaires ni espaces."""
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    return {re.sub(r"\s+", "", ln.split("#", 1)[0]) for ln in lines} - {""}


def test_pyproject_parses_and_declares_the_package(pyproject) -> None:
    project = pyproject["project"]
    assert project["name"] == "portfolio-lab"
    assert project["dynamic"] == ["version"]
    assert pyproject["tool"]["setuptools"]["dynamic"]["version"] == {
        "attr": "portfolio_lab.__version__"
    }
    assert pyproject["tool"]["pytest"]["ini_options"]["testpaths"] == ["tests"]
    assert not (ROOT / "pytest.ini").exists()  # une seule config pytest


def test_ruff_rules_are_the_ci_rules(pyproject) -> None:
    assert pyproject["tool"]["ruff"]["lint"]["select"] == CI_RULES
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    ruff_runs = [ln for ln in ci.splitlines() if "run: ruff check" in ln]
    assert ruff_runs and all("--select" not in ln for ln in ruff_runs)  # règles lues dans pyproject


def test_requirements_mirror_pyproject(pyproject) -> None:
    project = pyproject["project"]
    extras = project["optional-dependencies"]
    declared = set(project["dependencies"]) | set(extras["wiki"]) | set(extras["notebooks"])
    assert _requirements() == declared
    # ruff et pytest : extra [dev] et job CI seulement, jamais requirements.txt (T-019).
    assert not {r for r in _requirements() if r.startswith(("ruff", "pytest"))}


@pytest.mark.parametrize("extra", ["dev", "validation"])
def test_ci_extras_pin_the_ci_versions(pyproject, extra) -> None:
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    pins = pyproject["project"]["optional-dependencies"][extra]
    assert pins
    for pin in pins:
        assert "==" in pin and f'"{pin}"' in ci, pin


def test_pypfopt_is_test_only(pyproject) -> None:
    """PyPortfolioOpt : extra [validation] et CI seulement, ni requirements.txt ni le paquet."""
    assert not {r for r in _requirements() if r.lower().startswith("pyportfolioopt")}
    assert not any("pyportfolioopt" in d.lower() for d in pyproject["project"]["dependencies"])
    for path in (ROOT / "portfolio_lab").rglob("*.py"):
        assert "pypfopt" not in path.read_text(encoding="utf-8"), path


def test_wheel_contains_the_whole_package_and_nothing_else(tmp_path, monkeypatch) -> None:
    build_meta = pytest.importorskip("setuptools.build_meta")
    src = tmp_path / "src"
    src.mkdir()
    for name in ("pyproject.toml", "README.md"):
        shutil.copy(ROOT / name, src / name)
    shutil.copytree(ROOT / "portfolio_lab", src / "portfolio_lab",
                    ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.chdir(src)
    wheel = tmp_path / "dist" / build_meta.build_wheel(str(tmp_path / "dist"))

    names = zipfile.ZipFile(wheel).namelist()
    modules = sorted(n for n in names if n.endswith(".py"))
    expected = sorted(p.relative_to(ROOT).as_posix()
                      for p in (ROOT / "portfolio_lab").rglob("*.py")
                      if "__pycache__" not in p.parts)
    assert modules == expected
    assert {n.split("/")[0] for n in names} == {
        "portfolio_lab", f"portfolio_lab-{portfolio_lab.__version__}.dist-info"
    }


def test_ruff_check_passes_if_ruff_is_installed() -> None:
    ruff = shutil.which("ruff") or shutil.which("ruff", path=str(Path(sys.executable).parent))
    if ruff is None:
        pytest.skip("ruff absent de l'environnement (installé dans le job CI seulement)")
    out = subprocess.run([ruff, "check", "--no-cache", "portfolio_lab", "tests"], cwd=ROOT,
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stdout + out.stderr


def test_suite_collects_without_tomllib() -> None:
    """Python 3.10 simulé (tomllib introuvable) : toute la suite se collecte encore (T-046).

    pytest lit lui-même pyproject.toml (tomllib, ou le paquet tomli sous 3.10) : on ne bloque
    tomllib qu'après sa configuration, au moment où les modules de test sont importés.
    """
    code = (
        "import sys, pytest\n"
        "class Py310:\n"
        "    def pytest_configure(self, config):\n"
        "        sys.modules['tomllib'] = None  # import tomllib -> ModuleNotFoundError\n"
        "sys.exit(pytest.main(['--collect-only', '-q', '-p', 'no:cacheprovider', 'tests'],\n"
        "                     plugins=[Py310()]))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True,
                         text=True, timeout=120)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    assert "test_packaging.py::test_requirements_mirror_pyproject" in out.stdout
