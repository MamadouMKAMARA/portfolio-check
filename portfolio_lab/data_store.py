"""Snapshots de prix datés : Parquet hors git + manifest JSON versionné (B-013, ADR 0002).

Un snapshot ``<source>_<AAAA-MM-JJ>`` (suffixe ``-xxx`` facultatif) tient en deux fichiers
sous la racine du dépôt :

- ``data_cache/<name>.parquet`` : les prix (ignoré par git, à sauvegarder ailleurs) ;
- ``data/manifests/<name>.json`` : la description versionnée, avec l'empreinte SHA-256.

L'empreinte porte sur les VALEURS (et non sur les octets du fichier) : elle ne dépend ni
des versions de pandas ou pyarrow, ni de l'unité des dates de l'index.

Usage :
    m = save_snapshot(prices, "yfinance_2026-12-22", source="yfinance")
    prices = load_snapshot(m.name)          # lève SnapshotIntegrityError si altéré
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import struct
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import pandas as pd

HASH_VERSION = "v1"
_NAME_RE = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9_-]*_([0-9]{4}-[0-9]{2}-[0-9]{2})(?:-[A-Za-z0-9]+)?")
_INDEX_IN_FILE = "__date__"  # nom fixe dans le Parquet ; le vrai nom est dans le manifest
_MAX_EXACT_INT = 2**53       # au-delà, un entier n'est plus exact en float64


class SnapshotIntegrityError(ValueError):
    """Le snapshot sur disque ne correspond plus à son manifest (altéré ou illisible)."""


@dataclass
class Manifest:
    """Description versionnée d'un snapshot (un fichier JSON)."""

    name: str
    created: str
    source: str
    tickers: list[str]
    start: str
    end: str
    shape: list[int]
    sha256: str
    hash_version: str
    freq: Optional[str]
    index_name: Optional[str]
    columns_name: Optional[str]
    pandas: str
    pyarrow: str
    constituents: Optional[str]

    @property
    def snapshot_id(self) -> str:
        return self.name


# --------------------------------------------------------------------------- #
#  Forme canonique et empreinte                                                #
# --------------------------------------------------------------------------- #
def _normalize(prices: pd.DataFrame) -> pd.DataFrame:
    """Copie canonique : float64, index en ns, un seul motif NaN, pas de -0.0.

    Lève ``ValueError`` plutôt que de convertir avec perte.
    """
    if not isinstance(prices, pd.DataFrame):
        raise ValueError(f"prix : DataFrame attendu, obtenu {type(prices).__name__}")
    if prices.empty:
        raise ValueError("prix : tableau vide")

    columns = list(prices.columns)
    if not all(isinstance(c, str) for c in columns):
        raise ValueError("prix : les noms de colonnes doivent être textuels")
    if prices.columns.has_duplicates:
        raise ValueError("prix : colonnes en doublon")

    index = prices.index
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError(f"prix : DatetimeIndex attendu, obtenu {type(index).__name__}")
    if index.tz is not None:
        raise ValueError("prix : index avec fuseau horaire (utiliser tz_localize(None))")
    if index.hasnans:
        raise ValueError("prix : NaT dans l'index")
    if index.has_duplicates:
        raise ValueError("prix : dates en doublon dans l'index")
    if not index.is_monotonic_increasing:
        raise ValueError("prix : index non trié")

    for label, value in (("index.name", index.name), ("columns.name", prices.columns.name)):
        if value is not None and not isinstance(value, str):
            raise ValueError(f"prix : {label} doit être textuel ou None, obtenu {value!r}")

    values = np.empty(prices.shape, dtype="float64")
    for j, name in enumerate(columns):
        col = prices.iloc[:, j]
        kind = col.dtype
        is_int = pd.api.types.is_integer_dtype(kind)
        is_float = pd.api.types.is_float_dtype(kind) and getattr(kind, "itemsize", 8) <= 8
        if not (is_int or is_float):
            raise ValueError(f"prix : colonne {name!r} : valeurs non numériques ({kind})")
        if is_int and ((col > _MAX_EXACT_INT) | (col < -_MAX_EXACT_INT)).any():
            raise ValueError(f"prix : colonne {name!r} : entiers trop grands, "
                             "perte de précision en float64")
        values[:, j] = col.to_numpy(dtype="float64", na_value=np.nan)
    values += 0.0                        # -0.0 -> 0.0
    values[np.isnan(values)] = np.nan    # un seul motif de NaN

    dates = index.as_unit("ns")          # lève si une date sort de la plage en ns
    return pd.DataFrame(
        values,
        index=pd.DatetimeIndex(dates.to_numpy(), name=index.name),
        columns=pd.Index(columns, name=prices.columns.name),
    )


def _fingerprint(frame: pd.DataFrame) -> str:
    """Empreinte v1 d'un tableau déjà canonique. Les longueurs évitent les ambiguïtés."""
    def size(n: int) -> bytes:
        return struct.pack("<Q", n)

    digest = hashlib.sha256(HASH_VERSION.encode())
    digest.update(size(frame.shape[1]))
    for name in frame.columns:
        raw = name.encode("utf-8")
        digest.update(size(len(raw)) + raw)
    digest.update(size(frame.shape[0]))
    digest.update(frame.index.asi8.astype("<i8").tobytes())
    values = np.ascontiguousarray(frame.to_numpy(), dtype="<f8").tobytes()
    digest.update(size(len(values)))
    digest.update(values)
    return digest.hexdigest()


def prices_sha256(prices: pd.DataFrame) -> str:
    """Empreinte SHA-256 des valeurs, des dates et des noms de colonnes (dans l'ordre)."""
    return _fingerprint(_normalize(prices))


# --------------------------------------------------------------------------- #
#  Fichiers                                                                    #
# --------------------------------------------------------------------------- #
def _require_pyarrow() -> str:
    """Renvoie la version de pyarrow (import paresseux)."""
    try:
        import pyarrow
    except ImportError as exc:  # pragma: no cover
        raise ImportError("pyarrow requis : pip install pyarrow") from exc
    return pyarrow.__version__


def _paths(name: str, root: str | Path) -> tuple[Path, Path]:
    """Chemins (Parquet, manifest) d'un nom validé (aucun séparateur de chemin possible)."""
    match = _NAME_RE.fullmatch(name)
    if match:
        try:
            _dt.date.fromisoformat(match.group(1))
        except ValueError:
            match = None
    if not match:
        raise ValueError(f"nom de snapshot invalide : {name!r} "
                         "(attendu <source>_<AAAA-MM-JJ>[-suffixe])")
    root = Path(root)
    return root / "data_cache" / f"{name}.parquet", root / "data" / "manifests" / f"{name}.json"


@contextmanager
def _atomic(path: Path) -> Iterator[Path]:
    """Donne un fichier temporaire voisin de `path`, renommé sur `path` en cas de succès."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _day(stamp: pd.Timestamp) -> str:
    """Date du manifest : AAAA-MM-JJ, avec l'heure seulement si elle n'est pas minuit."""
    return stamp.date().isoformat() if stamp == stamp.normalize() else stamp.isoformat()


def _description(frame: pd.DataFrame) -> dict:
    """Champs du manifest qui se déduisent des données."""
    return {"tickers": list(frame.columns), "shape": list(frame.shape),
            "start": _day(frame.index[0]), "end": _day(frame.index[-1])}


def _read_manifest(path: Path) -> Manifest:
    if not path.is_file():
        raise FileNotFoundError(f"manifest introuvable : {path}")
    try:
        manifest = Manifest(**json.loads(path.read_text(encoding="utf-8")))
    except (ValueError, TypeError) as exc:
        raise SnapshotIntegrityError(f"manifest illisible : {path} ({exc})") from exc
    if manifest.name != path.stem:
        raise SnapshotIntegrityError(f"{path} : le manifest porte un autre nom "
                                     f"({manifest.name!r})")
    if manifest.hash_version != HASH_VERSION:
        raise ValueError(f"{path} : version d'empreinte inconnue {manifest.hash_version!r} "
                         f"(gérée : {HASH_VERSION!r})")
    return manifest


def _read_parquet(path: Path) -> pd.DataFrame:
    """Relit un Parquet sous forme canonique ; toute anomalie devient une erreur d'intégrité."""
    _require_pyarrow()
    try:
        raw = pd.read_parquet(path, engine="pyarrow")
    except PermissionError:
        raise
    except Exception as exc:  # pyarrow lève des types variés sur un fichier corrompu
        raise SnapshotIntegrityError(f"Parquet illisible : {path} ({exc})") from exc
    try:
        return _normalize(raw)
    except ValueError as exc:
        raise SnapshotIntegrityError(f"Parquet altéré : {path} ({exc})") from exc


# --------------------------------------------------------------------------- #
#  API                                                                         #
# --------------------------------------------------------------------------- #
def save_snapshot(prices: pd.DataFrame, name: str, root: str | Path = ".", *, source: str,
                  constituents: Optional[str] = None,
                  created: Optional[str] = None) -> Manifest:
    """Enregistre `prices` sous le nom `name`, sans jamais écraser un autre contenu.

    ``root`` est la racine du dépôt. Réenregistrer le même contenu rend le manifest
    existant (et réécrit le Parquet s'il manque). ``created`` : date AAAA-MM-JJ
    (aujourd'hui par défaut). ``constituents`` : nom du snapshot des constituants.
    """
    parquet, manifest_path = _paths(name, root)
    if not isinstance(source, str):
        raise ValueError(f"source : texte attendu, obtenu {type(source).__name__}")
    if constituents is not None and not isinstance(constituents, str):
        raise ValueError("constituents : texte ou None attendu, obtenu "
                         f"{type(constituents).__name__}")
    frame = _normalize(prices)

    freq = prices.index.freq
    freqstr = None if freq is None else freq.freqstr
    if freq is not None and pd.tseries.frequencies.to_offset(freqstr) != freq:
        raise ValueError(f"prix : fréquence {freq!r} impossible à stocker dans le manifest "
                         "(mettre index.freq à None)")

    created = created or _dt.date.today().isoformat()
    _dt.date.fromisoformat(created)
    manifest = Manifest(
        name=name, created=created, source=source, **_description(frame),
        sha256=_fingerprint(frame), hash_version=HASH_VERSION, freq=freqstr,
        index_name=frame.index.name, columns_name=frame.columns.name,
        pandas=pd.__version__, pyarrow=_require_pyarrow(), constituents=constituents,
    )
    # Sérialisé avant toute écriture : une erreur ne laisse rien sur le disque.
    text = json.dumps(asdict(manifest), ensure_ascii=False, indent=2, sort_keys=True)
    payload = (text + "\n").encode("utf-8")

    if manifest_path.exists():
        old = _read_manifest(manifest_path)
        fields = ("name", "sha256", "source", "constituents", "freq", "index_name",
                  "columns_name")
        differ = [f for f in fields if getattr(old, f) != getattr(manifest, f)]
        if differ:
            raise FileExistsError(f"snapshot {name!r} déjà enregistré avec d'autres valeurs "
                                  f"de {differ} : choisir un autre nom")
        manifest = old
        write_parquet = not parquet.exists()
        if not write_parquet:
            load_snapshot(name, root)  # un Parquet abîmé ne passe pas en silence
    else:
        write_parquet = not parquet.exists()
        if not write_parquet:  # interruption entre les deux écritures
            try:
                same = _fingerprint(_read_parquet(parquet)) == manifest.sha256
            except SnapshotIntegrityError:
                same = False
            if not same:
                raise FileExistsError(f"{parquet} existe sans manifest, avec un autre "
                                      "contenu : le déplacer ou choisir un autre nom")

    if write_parquet:
        stored = frame.rename_axis(index=_INDEX_IN_FILE, columns=None)
        with _atomic(parquet) as tmp:
            stored.to_parquet(tmp, engine="pyarrow", index=True)
    if not manifest_path.exists():
        with _atomic(manifest_path) as tmp:
            tmp.write_bytes(payload)
    return manifest


def load_snapshot(name: str, root: str | Path = ".", *, verify: bool = True) -> pd.DataFrame:
    """Recharge les prix d'un snapshot (float64, index en ns, fréquence et noms d'origine).

    ``verify=True`` recalcule l'empreinte sur les valeurs relues et lève
    `SnapshotIntegrityError` si elle, ou les tickers, la forme ou les dates, diffèrent du
    manifest.
    """
    parquet, manifest_path = _paths(name, root)
    manifest = _read_manifest(manifest_path)
    if not parquet.is_file():
        raise FileNotFoundError(f"prix absents : {parquet} (ignoré par git : restaurer la "
                                "sauvegarde)")
    frame = _read_parquet(parquet)
    if verify:
        if _fingerprint(frame) != manifest.sha256:
            raise SnapshotIntegrityError(f"{parquet} : empreinte différente de celle du "
                                         "manifest")
        differ = [field for field, value in _description(frame).items()
                  if getattr(manifest, field) != value]
        if differ:
            raise SnapshotIntegrityError(f"{manifest_path} : {differ} ne correspond pas aux "
                                         "données relues")
    frame.columns.name = manifest.columns_name
    try:
        frame.index = pd.DatetimeIndex(frame.index, freq=manifest.freq)
    except ValueError as exc:
        raise SnapshotIntegrityError(
            f"{parquet} : dates incompatibles avec la fréquence {manifest.freq!r}") from exc
    frame.index.name = manifest.index_name  # à part : DatetimeIndex(name=None) garde l'ancien
    return frame


def list_snapshots(root: str | Path = ".") -> list[Manifest]:
    """Manifests présents sous `root`, triés par nom (le Parquet n'est pas vérifié)."""
    folder = Path(root) / "data" / "manifests"
    return [_read_manifest(p) for p in sorted(folder.glob("*.json"), key=lambda p: p.stem)]


__all__ = ["Manifest", "SnapshotIntegrityError", "save_snapshot", "load_snapshot",
           "list_snapshots", "prices_sha256"]
