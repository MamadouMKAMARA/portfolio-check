"""Accès aux données : composants du S&P 500, prix ajustés, nettoyage.

Inclut aussi un générateur de prix SYNTHÉTIQUES (`make_synthetic_prices`) pour
exécuter le code hors-ligne (CI, démonstration sans réseau). Les données
synthétiques ne servent JAMAIS de résultat de recherche : elles ne valident que
la plomberie du pipeline.
"""
from __future__ import annotations

from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

# Fallback minimal si Wikipédia est inaccessible (réseau coupé, etc.)
_FALLBACK = {
    "AAPL": "Information Technology", "MSFT": "Information Technology", "NVDA": "Information Technology",
    "AMZN": "Consumer Discretionary", "GOOGL": "Communication Services", "META": "Communication Services",
    "BRK-B": "Financials", "JPM": "Financials", "V": "Financials", "JNJ": "Health Care",
    "UNH": "Health Care", "XOM": "Energy", "PG": "Consumer Staples", "HD": "Consumer Discretionary",
    "MA": "Financials", "LLY": "Health Care", "AVGO": "Information Technology", "CVX": "Energy",
}


def get_sp500_constituents(snapshot: str | Path | None = None) -> pd.DataFrame:
    """DataFrame indexé par ticker (index ``ticker``) avec une colonne 'sector' (GICS).

    - ``snapshot=None`` (défaut) : liste du jour sur Wikipédia, puis repli de 18 tickers
      codés en dur si Wikipédia est inaccessible.
    - ``snapshot=<chemin>`` : relit un snapshot daté et versionné (CSV ``ticker,sector``,
      cf. ``data/snapshots/README.md``), sans aucun accès réseau. Un snapshot absent ou
      invalide lève une erreur : jamais de repli silencieux sur Wikipédia.

    Tickers à la forme Yahoo dans tous les cas (``BRK.B`` → ``BRK-B``).
    """
    if snapshot is not None:
        return _read_constituents_snapshot(Path(snapshot))

    import requests

    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        response = requests.get(url, headers=headers, timeout=15)
        df = pd.read_html(StringIO(response.text))[0]
        df["Symbol"] = _yahoo_tickers(df["Symbol"])  # BRK.B -> BRK-B (Yahoo)
        out = df.set_index("Symbol")[["GICS Sector"]].rename(columns={"GICS Sector": "sector"})
        out.index.name = "ticker"
        print(f"[OK] {len(out)} composants récupérés depuis Wikipédia.")
        return out
    except Exception as e:  # pragma: no cover - dépend du réseau
        print(f"[FALLBACK] Wikipédia inaccessible ({e}). Liste codée en dur.")
        out = pd.DataFrame.from_dict(_FALLBACK, orient="index", columns=["sector"])
        out.index.name = "ticker"
        return out


def _yahoo_tickers(tickers) -> pd.Index:
    """Normalisation Yahoo des tickers : ``BRK.B`` → ``BRK-B``."""
    return pd.Index(tickers, dtype=str).str.strip().str.replace(".", "-", regex=False)


def _validate_constituents(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Forme canonique d'un snapshot : index ``ticker`` unique (forme Yahoo), trié,
    une seule colonne ``sector`` non vide. Lève ``ValueError`` sinon (échec visible)."""
    if list(df.columns) != ["sector"]:
        raise ValueError(f"{source} : colonnes attendues ['sector'], obtenues {list(df.columns)}")
    out = df.copy()
    out.index = _yahoo_tickers(out.index)
    out.index.name = "ticker"
    if (out.index == "").any():
        raise ValueError(f"{source} : ticker vide")
    dup = out.index[out.index.duplicated()].unique()
    if len(dup):
        raise ValueError(f"{source} : ticker en doublon (après normalisation Yahoo) : {list(dup)}")
    sector = out["sector"].astype("string").str.strip()
    empty = out.index[sector.isna() | (sector == "")]
    if len(empty):
        raise ValueError(f"{source} : secteur vide pour {list(empty)}")
    out["sector"] = sector.astype(object)
    return out.sort_index()


def _read_constituents_snapshot(path: Path) -> pd.DataFrame:
    """Lit un snapshot ``ticker,sector`` sans réseau (``NA`` reste un ticker, pas un NaN)."""
    if not path.is_file():
        raise FileNotFoundError(f"snapshot des constituants introuvable : {path}")
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    if list(raw.columns) != ["ticker", "sector"]:
        raise ValueError(f"{path} : colonnes attendues ['ticker', 'sector'], "
                         f"obtenues {list(raw.columns)}")
    return _validate_constituents(raw.set_index("ticker"), str(path))


def save_constituents_snapshot(df: pd.DataFrame, path: str | Path) -> Path:
    """Écrit ``df`` (index = tickers, colonne 'sector') en snapshot CSV ``ticker,sector``.

    Écriture déterministe : tickers normalisés (forme Yahoo) et triés, UTF-8, fins de
    ligne ``\\n`` ; le même DataFrame donne les mêmes octets sur toute machine.
    Les répertoires parents sont créés au besoin. Renvoie le chemin écrit.
    """
    path = Path(path)
    out = _validate_constituents(df, "save_constituents_snapshot")
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index_label="ticker", encoding="utf-8", lineterminator="\n")
    return path


def download_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Prix de clôture AJUSTÉS (dividendes/splits) via yfinance."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover
        raise ImportError("yfinance requis : pip install yfinance") from exc
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False, threads=True)
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    return prices.sort_index()


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Trie par date et remplit chaque trou par le dernier prix connu, sans regarder le futur.

    Aucun titre n'est choisi ici (B-039) : écarter un titre selon ses trous de toute la période
    ferait dépendre les décisions passées de données futures. Ce choix appartient au moteur, par
    fenêtre d'estimation (`walk_forward.iter_windows`). Seuls partent les lignes et les titres
    sans aucun prix (ex. téléchargement échoué). Le tri est stable : des dates en double gardent
    leur ordre, quel que soit le nombre de lignes futures.

    Un NaN restant signifie « pas encore coté » : calculer les rendements avec
    `compute_returns(..., drop="all")`, sinon l'historique commence au dernier titre introduit.
    Limite : un titre radié garde son dernier prix, donc un rendement de 0 %, jusqu'à la fin.
    """
    return prices.sort_index(kind="stable").ffill().dropna(how="all").dropna(axis=1, how="all")


def clean_prices_in_sample(prices: pd.DataFrame, max_missing: float = 0.05) -> pd.DataFrame:
    """Panneau sans NaN, titres choisis sur TOUTE la période : usage EN échantillon seulement.

    Écarte les titres dont plus de `max_missing` des prix manquent, puis les dates où un titre
    gardé n'est pas encore coté. Valable si la décision se prend à la fin de la période
    (`run_experiment`) ou pour explorer. Dans un backtest, c'est une fuite (B-039) : utiliser
    `clean_prices`.
    """
    keep = prices.columns[prices.isna().mean() <= max_missing]
    return prices[keep].sort_index(kind="stable").ffill().dropna(how="any")


def make_synthetic_prices(constituents: pd.DataFrame, start: str = "2018-01-01",
                          end: str = "2025-12-31", seed: int = 42) -> pd.DataFrame:
    """Panel de prix SYNTHÉTIQUES (mouvement brownien géométrique corrélé par secteur).

    Hors-ligne uniquement : permet de faire tourner notebooks et tests sans réseau.
    La structure de corrélation intra-secteur est volontairement réaliste (≈0.5)
    pour que les estimateurs de covariance produisent des sorties non triviales.
    """
    rng = np.random.default_rng(seed)
    tickers = list(constituents.index)
    sectors = constituents["sector"].fillna("Unknown")
    n = len(tickers)
    dates = pd.bdate_range(start=start, end=end)
    T = len(dates)

    # facteur marché commun + facteur sectoriel + bruit idiosyncratique
    market = rng.normal(0.0004, 0.010, T)
    uniq_sectors = sectors.unique()
    sector_factor = {s: rng.normal(0.0001, 0.006, T) for s in uniq_sectors}

    rets = np.zeros((T, n))
    for j, tk in enumerate(tickers):
        beta = rng.uniform(0.7, 1.4)
        load_sec = rng.uniform(0.3, 0.8)
        idio = rng.normal(0.0, rng.uniform(0.008, 0.018), T)
        drift = rng.uniform(-0.0001, 0.0005)
        rets[:, j] = drift + beta * market + load_sec * sector_factor[sectors.iloc[j]] + idio

    prices = 100.0 * np.exp(np.cumsum(rets, axis=0))
    return pd.DataFrame(prices, index=dates, columns=tickers)


__all__ = ["get_sp500_constituents", "save_constituents_snapshot", "download_prices",
           "clean_prices", "clean_prices_in_sample", "make_synthetic_prices"]
