"""B-013 : snapshots de prix datés + manifest (`portfolio_lab/data_store.py`). Hors ligne."""
from __future__ import annotations

import datetime as dt
import json
import os

import numpy as np
import pandas as pd
import pytest

import portfolio_lab as pl
from portfolio_lab.data_store import (Manifest, SnapshotIntegrityError, list_snapshots,
                                      load_snapshot, prices_sha256, save_snapshot)

NAME = "synthetique_2026-12-22"

# Empreinte v1 de `_small()`, calculée une fois hors du module (struct + hashlib).
# Si elle change, les manifests déjà versionnés deviennent faux : ne pas la « mettre à jour ».
FROZEN_SHA256 = "af98ffb968ba56abcd295dab05709c779c3fc42f7cedfb0a4d099c2713a8a027"


def _synthetic() -> pd.DataFrame:
    constituents = pd.DataFrame(
        {"sector": ["Energy", "Energy", "Financials", "Health Care"]},
        index=pd.Index(["AAA", "BBB", "CCC", "DDD"], name="ticker"))
    return pl.make_synthetic_prices(constituents, start="2023-01-01", end="2023-12-31", seed=7)


def _normalized(df: pd.DataFrame) -> pd.DataFrame:
    """Forme attendue au rechargement : float64, index en ns, colonnes reconstruites."""
    out = df.astype("float64")
    out.index = df.index.as_unit("ns")
    out.index.freq = df.index.freq
    out.columns = pd.Index(list(df.columns), name=df.columns.name)
    return out


def _small() -> pd.DataFrame:
    return pd.DataFrame(
        {"AAA": [1.5, np.nan, -0.0], "Été": [100.0, 101.25, 99.5]},
        index=pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-05"]))


def _save(df, root, name=NAME, **kw) -> Manifest:
    kw.setdefault("source", "synthetique")
    return save_snapshot(df, name, root, **kw)


def _parquet(root, name=NAME):
    return root / "data_cache" / f"{name}.parquet"


def _manifest_path(root, name=NAME):
    return root / "data" / "manifests" / f"{name}.json"


# ------------------------------------------------------------------ aller-retour #
def test_round_trip_is_strict(tmp_path) -> None:
    prices = _synthetic()
    prices.index.name = "Date"
    prices.columns.name = "Ticker"
    before = prices.copy()
    manifest = _save(prices, tmp_path, constituents="sp500_constituents_2026-12-10",
                     created="2026-12-22")
    back = load_snapshot(NAME, tmp_path)

    pd.testing.assert_frame_equal(back, _normalized(prices), check_freq=True,
                                  check_exact=True)
    assert back.index.freq == prices.index.freq is not None
    assert (back.index.name, back.columns.name) == ("Date", "Ticker")
    assert back.index.unit == "ns"
    pd.testing.assert_frame_equal(prices, before)  # l'entrée n'est pas modifiée

    assert manifest.snapshot_id == manifest.name == NAME
    assert manifest.tickers == ["AAA", "BBB", "CCC", "DDD"]
    assert manifest.shape == [len(prices), 4]
    assert (manifest.start, manifest.end) == ("2023-01-02", "2023-12-29")
    assert manifest.created == "2026-12-22"
    assert manifest.freq == "B"
    assert manifest.hash_version == "v1"
    assert manifest.constituents == "sp500_constituents_2026-12-10"
    assert manifest.sha256 == prices_sha256(prices) == prices_sha256(back)


def test_manifest_file_is_sorted_utf8_json(tmp_path) -> None:
    manifest = _save(_small(), tmp_path)
    text = _manifest_path(tmp_path).read_text(encoding="utf-8")
    assert text.endswith("}\n") and "Été" in text
    data = json.loads(text)
    assert list(data) == sorted(data)
    assert set(data) == {"name", "created", "source", "tickers", "start", "end", "shape",
                         "sha256", "hash_version", "freq", "index_name", "columns_name",
                         "pandas", "pyarrow", "constituents"}
    assert data["constituents"] is None and data["freq"] is None
    assert Manifest(**data) == manifest
    assert data["created"] == dt.date.today().isoformat()


def test_round_trip_keeps_leading_and_inner_nans(tmp_path) -> None:
    prices = _synthetic()
    prices.iloc[:20, 0] = np.nan
    prices.iloc[50:53, 2] = np.nan
    prices.iloc[:, 3] = np.nan
    _save(prices, tmp_path)
    pd.testing.assert_frame_equal(load_snapshot(NAME, tmp_path), _normalized(prices),
                                  check_exact=True)


def test_input_is_not_mutated() -> None:
    prices = _small()
    before = prices.to_numpy().copy()
    prices_sha256(prices)
    assert prices.to_numpy().tobytes() == before.tobytes()  # -0.0 reste -0.0 chez l'appelant


# ------------------------------------------------------------------ empreinte #
def test_frozen_fingerprint() -> None:
    assert prices_sha256(_small()) == FROZEN_SHA256


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_fingerprint_ignores_index_unit_and_column_dtype(unit) -> None:
    for dtype in (object, "string"):
        other = _small()
        other.index = other.index.as_unit(unit)
        other.columns = pd.Index(list(other.columns), dtype=dtype)
        assert prices_sha256(other) == FROZEN_SHA256


def test_fingerprint_ignores_nan_payload_negative_zero_and_nullable_dtype() -> None:
    other = _small()
    other.iloc[1, 0] = np.frombuffer(np.uint64(0x7FF8000000000123).tobytes())[0]
    other.iloc[2, 0] = 0.0
    assert prices_sha256(other) == FROZEN_SHA256
    assert prices_sha256(_small().astype("Float64")) == FROZEN_SHA256


@pytest.mark.parametrize("change", [
    lambda d: d.mask(d == 101.25, 101.2500001),
    lambda d: d.set_axis(d.index + pd.Timedelta(days=1)),
    lambda d: d.rename(columns={"AAA": "AAB"}),
    lambda d: d[["Été", "AAA"]],
    lambda d: d.set_axis(["Été", "AAA"], axis=1),
    lambda d: d.iloc[:2],
])
def test_fingerprint_is_sensitive(change) -> None:
    assert prices_sha256(change(_small())) != FROZEN_SHA256


def test_fingerprint_separates_column_names_unambiguously() -> None:
    a = _small().set_axis(["ab", "c"], axis=1)
    b = _small().set_axis(["a", "bc"], axis=1)
    assert prices_sha256(a) != prices_sha256(b)


# ------------------------------------------------------------------ entrées refusées #
def _idx(values) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(values)


@pytest.mark.parametrize("change, match", [
    (lambda d: d.reset_index(drop=True), "DatetimeIndex"),
    (lambda d: d.set_axis(d.index.tz_localize("UTC")), "fuseau"),
    (lambda d: d.set_axis(_idx(["2024-01-02", None, "2024-01-05"])), "NaT"),
    (lambda d: d.set_axis(_idx(["2024-01-02", "2024-01-02", "2024-01-05"])), "doublon"),
    (lambda d: d.iloc[::-1], "trié"),
    (lambda d: d.set_axis(["AAA", "AAA"], axis=1), "doublon"),
    (lambda d: d.set_axis(["AAA", 2], axis=1), "textuels"),
    (lambda d: d.astype({"AAA": str}), "numériques"),
    (lambda d: d.astype({"AAA": object}), "numériques"),
    (lambda d: d.assign(AAA=[True, False, True]), "numériques"),
    (lambda d: d.assign(AAA=[1 + 1j, 2, 3]), "numériques"),
    (lambda d: d.assign(AAA=[2**53 + 1, 1, 2]), "précision"),
    (lambda d: d.iloc[:0], "vide"),
    (lambda d: d.rename_axis(3), "index.name"),
    (lambda d: d["AAA"], "DataFrame"),
])
def test_invalid_prices_fail_loudly(tmp_path, change, match) -> None:
    with pytest.raises(ValueError, match=match):
        _save(change(_small()), tmp_path)
    assert not list(tmp_path.iterdir())


def test_unrepresentable_freq_is_refused_before_writing(tmp_path) -> None:
    offset = pd.offsets.CustomBusinessDay(holidays=["2024-01-03"])
    prices = pd.DataFrame({"AAA": [1.0, 2.0, 3.0]},
                          index=pd.date_range("2024-01-02", periods=3, freq=offset))
    with pytest.raises(ValueError, match="fréquence"):
        _save(prices, tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", [
    "", "yf", "yf_2026-13-01", "yf_20261222", "_2026-12-22", "../yf_2026-12-22",
    "a/b_2026-12-22", "a\\b_2026-12-22", "yf_2026-12-22-", "yf_2026-12-22.json",
    "yf_2026-12-22\n", "yf_2026-12-22-a_b",
])
def test_invalid_names(tmp_path, name) -> None:
    with pytest.raises(ValueError, match="nom de snapshot"):
        _save(_small(), tmp_path, name)
    with pytest.raises(ValueError, match="nom de snapshot"):
        load_snapshot(name, tmp_path)


def test_suffix_name_and_list(tmp_path) -> None:
    assert list_snapshots(tmp_path) == []
    second = _save(_small(), tmp_path, "yf_sp500_2026-12-22-v2")
    first = _save(_small(), tmp_path, "abc_2026-12-21")
    assert list_snapshots(tmp_path) == [first, second]


# ------------------------------------------------------------------ intégrité #
def test_modified_value_is_detected(tmp_path) -> None:
    prices = _synthetic()
    _save(prices, tmp_path)
    raw = pd.read_parquet(_parquet(tmp_path))
    raw.iloc[3, 1] += 1e-9
    raw.to_parquet(_parquet(tmp_path))
    with pytest.raises(SnapshotIntegrityError, match="empreinte"):
        load_snapshot(NAME, tmp_path)
    assert load_snapshot(NAME, tmp_path, verify=False).shape == prices.shape


def test_modified_date_is_an_integrity_error_not_a_freq_error(tmp_path) -> None:
    _save(_synthetic(), tmp_path)
    raw = pd.read_parquet(_parquet(tmp_path))
    dates = list(raw.index)
    dates[-1] += pd.Timedelta(days=10)
    raw.index = pd.DatetimeIndex(dates, name=raw.index.name)
    raw.to_parquet(_parquet(tmp_path))
    with pytest.raises(SnapshotIntegrityError):
        load_snapshot(NAME, tmp_path)
    with pytest.raises(SnapshotIntegrityError):
        load_snapshot(NAME, tmp_path, verify=False)


def test_truncated_file(tmp_path) -> None:
    _save(_synthetic(), tmp_path)
    path = _parquet(tmp_path)
    path.write_bytes(path.read_bytes()[:-20])
    with pytest.raises(SnapshotIntegrityError, match="illisible") as info:
        load_snapshot(NAME, tmp_path)
    assert info.value.__cause__ is not None


def test_corrupted_bytes_never_pass_silently(tmp_path) -> None:
    prices = _synthetic()
    _save(prices, tmp_path)
    path = _parquet(tmp_path)
    good = path.read_bytes()
    raised = 0
    for pos in range(4, len(good), max(1, len(good) // 60)):
        bad = bytearray(good)
        bad[pos] ^= 0xFF
        path.write_bytes(bytes(bad))
        try:
            back = load_snapshot(NAME, tmp_path)
        except SnapshotIntegrityError:
            raised += 1
        else:  # octet sans effet sur les valeurs (métadonnées)
            pd.testing.assert_frame_equal(back, _normalized(prices), check_exact=True)
    assert raised > 0


def test_missing_files(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="manifest"):
        load_snapshot(NAME, tmp_path)
    _save(_small(), tmp_path)
    _parquet(tmp_path).unlink()
    with pytest.raises(FileNotFoundError, match="restaurer la sauvegarde"):
        load_snapshot(NAME, tmp_path)


def test_unreadable_or_unknown_manifest(tmp_path) -> None:
    _save(_small(), tmp_path)
    path = _manifest_path(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**data, "hash_version": "v9"}), encoding="utf-8")
    with pytest.raises(ValueError, match="version d'empreinte"):
        load_snapshot(NAME, tmp_path)
    path.write_text("{", encoding="utf-8")
    with pytest.raises(SnapshotIntegrityError, match="manifest"):
        load_snapshot(NAME, tmp_path)


# ------------------------------------------------------------------ écriture #
def test_same_content_is_idempotent_and_restores_the_parquet(tmp_path) -> None:
    first = _save(_small(), tmp_path, created="2026-12-22")
    text = _manifest_path(tmp_path).read_bytes()
    stamp = _parquet(tmp_path).stat().st_mtime_ns
    assert _save(_small(), tmp_path, created="2026-12-30") == first
    assert _parquet(tmp_path).stat().st_mtime_ns == stamp
    _parquet(tmp_path).unlink()
    assert _save(_small(), tmp_path) == first
    assert _manifest_path(tmp_path).read_bytes() == text
    load_snapshot(NAME, tmp_path)


@pytest.mark.parametrize("frame, kwargs", [
    (lambda d: d * 2, {}),
    (lambda d: d.rename_axis("Date"), {}),
    (lambda d: d, {"source": "autre"}),
    (lambda d: d, {"constituents": "sp500_constituents_2026-12-10"}),
])
def test_never_overwrites(tmp_path, frame, kwargs) -> None:
    _save(_small(), tmp_path)
    before = (_parquet(tmp_path).read_bytes(), _manifest_path(tmp_path).read_bytes())
    with pytest.raises(FileExistsError):
        _save(frame(_small()), tmp_path, **kwargs)
    assert before == (_parquet(tmp_path).read_bytes(), _manifest_path(tmp_path).read_bytes())


def test_same_content_over_a_corrupted_parquet_fails_loudly(tmp_path) -> None:
    _save(_small(), tmp_path)
    _parquet(tmp_path).write_bytes(b"abime")
    with pytest.raises(SnapshotIntegrityError):
        _save(_small(), tmp_path)


def test_parquet_without_manifest(tmp_path) -> None:
    """Interruption entre les deux écritures : reprise si même contenu, sinon refus."""
    _save(_small(), tmp_path)
    _manifest_path(tmp_path).unlink()
    before = _parquet(tmp_path).read_bytes()
    with pytest.raises(FileExistsError):
        _save(_small() * 2, tmp_path)
    assert _parquet(tmp_path).read_bytes() == before
    assert not _manifest_path(tmp_path).exists()
    _save(_small(), tmp_path)
    assert _parquet(tmp_path).read_bytes() == before
    load_snapshot(NAME, tmp_path)


def test_failed_write_leaves_no_temporary_file(tmp_path, monkeypatch) -> None:
    def boom(*args):
        raise OSError("disque plein")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="disque plein"):
        _save(_small(), tmp_path)
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


# ------------------------------------------------------------------ RunReport #
def test_run_report_cites_the_snapshot(tmp_path) -> None:
    manifest = _save(_small(), tmp_path)
    report = pl.RunReport("x", results_dir=str(tmp_path / "results"))
    assert report.snapshot_id is None and report.sha256 is None
    assert "Snapshot de données" not in report.capture().to_markdown()
    report.capture(snapshot=manifest)
    assert (report.snapshot_id, report.sha256) == (NAME, manifest.sha256)
    md = report.to_markdown()
    for text in ("Snapshot de données", NAME, "Empreinte SHA-256 des prix", manifest.sha256):
        assert text in md


# ------------------------------------------------------------------ audit, tour 1 #
def _edit_manifest(root, **changes) -> None:
    path = _manifest_path(root)
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**data, **changes}), encoding="utf-8")


def test_manifest_name_must_match_its_file(tmp_path) -> None:
    _save(_small(), tmp_path)
    _edit_manifest(tmp_path, name="autre_2026-12-22")
    for verify in (True, False):
        with pytest.raises(SnapshotIntegrityError, match="nom"):
            load_snapshot(NAME, tmp_path, verify=verify)
    with pytest.raises(SnapshotIntegrityError, match="nom"):
        list_snapshots(tmp_path)


@pytest.mark.parametrize("field, value", [
    ("tickers", ["AAA", "BBB"]),
    ("shape", [3, 3]),
    ("start", "2024-01-01"),
    ("end", "2024-01-06"),
])
def test_manifest_description_must_match_the_data(tmp_path, field, value) -> None:
    _save(_small(), tmp_path)
    _edit_manifest(tmp_path, **{field: value})
    with pytest.raises(SnapshotIntegrityError, match=field):
        load_snapshot(NAME, tmp_path)
    load_snapshot(NAME, tmp_path, verify=False)


@pytest.mark.parametrize("kwargs, match", [
    ({"source": object()}, "source"),
    ({"source": None}, "source"),
    ({"constituents": ["a"]}, "constituents"),
    ({"source": "\udcff"}, "utf-8"),
])
def test_bad_metadata_writes_nothing(tmp_path, kwargs, match) -> None:
    with pytest.raises(ValueError, match=match):
        _save(_small(), tmp_path, **kwargs)
    assert not list(tmp_path.iterdir())


def test_parquet_is_written_before_the_manifest(tmp_path, monkeypatch) -> None:
    replace = os.replace

    def fail_on_manifest(src, dst):
        if str(dst).endswith(".json"):
            raise OSError("panne")
        replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_on_manifest)
    with pytest.raises(OSError, match="panne"):
        _save(_small(), tmp_path)
    assert _parquet(tmp_path).is_file() and not _manifest_path(tmp_path).exists()
    assert not list(_manifest_path(tmp_path).parent.iterdir())
    monkeypatch.setattr(os, "replace", replace)
    _save(_small(), tmp_path)
    load_snapshot(NAME, tmp_path)


@pytest.mark.parametrize("change, expected", [
    (lambda d: d, "oui"),
    (lambda d: d.iloc[1:], "non (prix filtrés ou modifiés après chargement)"),
    (lambda d: d * 2, "non (prix filtrés ou modifiés après chargement)"),
    (lambda d: d.iloc[::-1], "non vérifiable (prix : index non trié)"),
])
def test_run_report_says_whether_the_run_used_the_snapshot(tmp_path, change, expected) -> None:
    manifest = _save(_synthetic(), tmp_path)
    prices = change(load_snapshot(NAME, tmp_path))
    report = pl.RunReport("x", results_dir=str(tmp_path / "results"))
    report.capture(prices=prices, snapshot=manifest)
    assert report._params["Prix du run = snapshot cité"] == expected


def test_run_report_without_prices_has_no_comparison(tmp_path) -> None:
    manifest = _save(_small(), tmp_path)
    report = pl.RunReport("x", results_dir=str(tmp_path / "results"))
    assert "Prix du run" not in report.capture(snapshot=manifest).to_markdown()
