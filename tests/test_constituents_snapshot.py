"""B-014 : snapshot versionné des constituants S&P 500 (`portfolio_lab/data.py`).

Aucun test ne touche le réseau : la garde `_no_network` de `conftest.py` (autouse) ferait
échouer toute connexion, ce qui prouve que `snapshot=...` lit le CSV sans réseau.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from portfolio_lab.data import get_sp500_constituents, save_constituents_snapshot

SNAPSHOT_DIR = Path(__file__).resolve().parents[1] / "data" / "snapshots"


def _versioned_snapshot() -> Path:
    files = sorted(SNAPSHOT_DIR.glob("sp500_constituents_*.csv"))
    assert files, f"aucun snapshot versionné dans {SNAPSHOT_DIR}"
    return files[-1]  # nom daté AAAA-MM-JJ : le tri lexical donne le plus récent


def test_versioned_snapshot_is_complete() -> None:
    df = get_sp500_constituents(snapshot=_versioned_snapshot())
    assert list(df.columns) == ["sector"]
    assert df.index.name == "ticker"
    assert df.index.is_unique
    assert len(df) >= 490
    assert df["sector"].notna().all() and (df["sector"].str.strip() != "").all()
    assert not df.index.str.contains(".", regex=False).any()  # forme Yahoo : BRK-B
    assert list(df.index) == sorted(df.index)


def test_versioned_snapshot_file_is_canonical() -> None:
    """Le fichier versionné est exactement ce que `save_constituents_snapshot` écrirait."""
    path = _versioned_snapshot()
    raw = path.read_bytes()
    assert raw.startswith(b"ticker,sector\n")
    assert b"\r" not in raw


def test_round_trip(tmp_path) -> None:
    df = pd.DataFrame(
        {"sector": ["Financials", "Information Technology", "Energy", "Health Care"]},
        index=pd.Index(["BRK.B", "AAPL", "XOM", "NA"], name="Symbol"),
    )
    path = tmp_path / "snap.csv"
    save_constituents_snapshot(df, path)
    back = get_sp500_constituents(snapshot=str(path))  # str accepté autant que Path

    # dtype explicite : `sector` est rendu en `object` ; sans ce dtype, pandas 3 construirait
    # l'attendu en `str` et le test dépendrait de la version de pandas.
    expected = pd.DataFrame(
        {"sector": ["Information Technology", "Financials", "Health Care", "Energy"]},
        index=pd.Index(["AAPL", "BRK-B", "NA", "XOM"], name="ticker"),
    ).astype({"sector": object})
    pd.testing.assert_frame_equal(back, expected)
    # écriture déterministe : réécrire le relu donne les mêmes octets
    path2 = tmp_path / "snap2.csv"
    save_constituents_snapshot(back, path2)
    assert path.read_bytes() == path2.read_bytes()


def test_save_creates_parent_dirs(tmp_path) -> None:
    df = pd.DataFrame({"sector": ["Energy"]}, index=["XOM"])
    path = tmp_path / "a" / "b" / "snap.csv"
    save_constituents_snapshot(df, path)
    assert path.read_text(encoding="utf-8") == "ticker,sector\nXOM,Energy\n"


@pytest.mark.parametrize(
    "content, match",
    [
        ("ticker,sector\nAAPL,Information Technology\nAAPL,Energy\n", "doublon"),
        ("ticker,sector\nAAPL,\n", "secteur vide"),
        ("ticker,industry\nAAPL,Tech\n", "colonnes"),
        ("ticker,sector\nBRK.B,Financials\nBRK-B,Financials\n", "doublon"),
    ],
)
def test_invalid_snapshot_fails_loudly(tmp_path, content, match) -> None:
    path = tmp_path / "bad.csv"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        get_sp500_constituents(snapshot=path)


def test_save_rejects_invalid_frame(tmp_path) -> None:
    df = pd.DataFrame({"sector": ["Energy", "Energy"]}, index=["XOM", "XOM"])
    with pytest.raises(ValueError, match="doublon"):
        save_constituents_snapshot(df, tmp_path / "x.csv")
    with pytest.raises(ValueError, match="colonnes"):
        save_constituents_snapshot(pd.DataFrame({"gics": ["Energy"]}, index=["XOM"]),
                                   tmp_path / "y.csv")


def test_missing_snapshot_raises(tmp_path) -> None:
    """Un snapshot demandé mais absent ne retombe jamais en silence sur Wikipédia."""
    with pytest.raises(FileNotFoundError):
        get_sp500_constituents(snapshot=tmp_path / "absent.csv")
