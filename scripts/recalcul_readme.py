"""Recalcule les chiffres de « Principaux enseignements » du README (B-048), hors ligne.

    python scripts/recalcul_readme.py --snapshot yfinance_AAAA-MM-JJ

Entrée : un snapshot de prix BRUTS (`portfolio_lab.data_store`) et le snapshot de constituants
que son manifest nomme. Sortie : un fichier Markdown dans `results/`. Le README n'est jamais
modifié.

Le calcul est découpé en parties (univers × nettoyage × bloc) gardées dans
`results/recalcul_parts/`. Un lancement interrompu reprend là où il s'est arrêté ; une partie
n'est reprise que si les prix, les constituants, les réglages, le code et les bibliothèques
sont identiques.
"""
from __future__ import annotations

import os
import sys

if __name__ == "__main__":
    # Un seul fil de calcul : mêmes derniers chiffres d'un lancement à l'autre, et moins de
    # mémoire. À fixer avant l'import de numpy.
    for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                      "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(_variable, "1")

import argparse
import hashlib
import json
import platform
import subprocess
from dataclasses import replace
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # le paquet de CE dépôt, pas une copie installée ailleurs

import clarabel  # noqa: E402
import cvxpy  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import portfolio_lab as pl  # noqa: E402
from portfolio_lab.backtest import WalkForwardBacktestConfig  # noqa: E402
from portfolio_lab.reporting import describe  # noqa: E402

SIMULATED = "DONNÉES SIMULÉES"
BEFORE, AFTER = "avant", "apres"

# Réglages fixes, repris des notebooks et des rapports de juin (fiche B-048).
WINDOW, STEP, COST_BPS, RF, W_MAX, SEED = 252, 21, 10.0, 0.04, 0.10, 42
UNIVERSES = {"sigma": 80, "mu": 100}  # cible de StratifiedBySector : notebooks covariance, return
UNIVERSE_LABELS = {"sigma": "univers Σ", "mu": "univers μ"}
BLOCKS = {"sigma": ("stats", "minvar", "maxsharpe", "strategies"),
          "mu": ("ic", "utility", "strategies")}
PARTS = [f"{u}-{c}-{b}" for u in UNIVERSES for c in (BEFORE, AFTER) for b in BLOCKS[u]]

COVARIANCES = {
    "Rolling-120": pl.RollingCovariance(window=120),
    "EWMA λ=0.94": pl.EWMACovariance(lam=0.94),
    "EWMA λ=0.97": pl.EWMACovariance(lam=0.97),
    "IEWMA": pl.IEWMACovariance(vol_halflife=63, corr_halflife=125),
    "Ledoit-Wolf": pl.LedoitWolfCovariance(),
    "OAS": pl.OASCovariance(),
    "Corr. constante": pl.ConstantCorrelationCovariance(),
}
MEANS = {
    "SampleMean": pl.SampleMean(),
    "RollingMean": pl.RollingMean(window=63),
    "EWMAMean": pl.EWMAMean(lam=0.94),
    "JamesStein": pl.JamesSteinMean(),
    "PCAFactor": pl.PCAFactorMean(n_factors=3),
}
MU_COVARIANCE = {"ewma-0.97": pl.EWMAMean(lam=0.97), "ewma-0.9": pl.EWMAMean(lam=0.9),
                 "sample": pl.SampleMean()}
MU_STRATEGIES = {"sample": "SampleMean", "rolling": "RollingMean", "ewma-0.94": "EWMAMean",
                 "james-stein": "JamesStein", "pca": "PCAFactor"}
# Avant ces dates, Yahoo rend un cours étranger ou de gré à gré, souvent recopié d'une séance à
# l'autre : prix ignorés (B-049). Sources :
# AMCR, fusion avec Bemis achevée, actions échangées au NYSE :
#   https://www.sec.gov/Archives/edgar/data/1748790/000174879019000003/amcor-2019form10xkxjune302.htm
# SW, cotation au NYSE annoncée :
#   https://www.lse.co.uk/rns/SWR/completion-of-listing-tlsqq1xg5cc4hw8.html
US_LISTING = {"AMCR": "2019-06-11", "SW": "2024-07-08"}
PERF_COLUMNS = ["CAGR (%)", "Vol annualized (%)", "Sharpe", "Fallback count"]
TURNOVER = "rotation réelle"


class Refus(Exception):
    """Le snapshot ne permet pas un calcul honnête : on s'arrête sans rien écrire."""


# --------------------------------------------------------------------------- #
#  Lecture et contrôles (sur les prix BRUTS, avant tout nettoyage)             #
# --------------------------------------------------------------------------- #
def longest_absence(prices: pd.Series) -> int | None:
    """Plus longue suite de séances sans prix après la première cotation ; None si jamais coté."""
    first = prices.first_valid_index()
    if first is None:
        return None
    missing = prices.loc[first:].isna()
    return int(missing.groupby((~missing).cumsum()).sum().max())


def check_raw_prices(raw: pd.DataFrame, threshold: int, declared_empty: set[str]) -> str:
    """Arrête sur un titre radié, troué ou vide. Ne choisit aucun titre."""
    absences = {t: longest_absence(raw[t]) for t in raw.columns}
    empty = sorted(t for t, n in absences.items() if n is None and t not in declared_empty)
    if empty:
        raise Refus(f"titres sans aucun prix : {', '.join(empty)}. Relancer le téléchargement, "
                    "ou, si c'est normal, le déclarer avec --sans-cotation TITRE.")
    bad = {t: n for t, n in absences.items() if n is not None and n > threshold}
    if bad:
        detail = ", ".join(f"{t} ({n} séances)" for t, n in sorted(bad.items()))
        raise Refus(f"plus de {threshold} séances d'absence après la première cotation : {detail}."
                    " Un tel titre resterait à 0 % de rendement ; à décider avant de calculer.")
    worst = max((t for t, n in absences.items() if n is not None), key=absences.get)
    late = int((raw.notna().any() & raw.iloc[0].isna()).sum())
    text = (f"{raw.shape[1]} titres contrôlés sur les prix bruts ; plus longue absence après la "
            f"première cotation : {absences[worst]} séances ({worst}), seuil {threshold} ; "
            f"{late} titres cotés après la première séance.")
    if declared_empty:
        text += f" Titres sans cotation déclarés : {', '.join(sorted(declared_empty))}."
    return text


def ignore_before_listing(raw: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Copie de `raw` sans les prix d'avant la cotation américaine. Date connue le jour même :
    aucun regard vers le futur."""
    out, notes = raw.copy(), []
    for ticker, date in US_LISTING.items():
        if ticker in out.columns:
            early = out.index < pd.Timestamp(date)
            notes.append(f"{ticker} avant le {date} ({int(out.loc[early, ticker].count())} prix)")
            out.loc[early, ticker] = np.nan
    text = f" Prix ignorés, avant la cotation américaine : {', '.join(notes)}." if notes else ""
    return out, text


def check_repeated_prices(prices: pd.DataFrame, limit: float) -> str:
    """Arrête si un titre répète trop souvent son prix : volatilité faussement basse."""
    returns = prices.pct_change(fill_method=None)
    zero = (returns == 0).astype(float).where(returns.notna())
    # Une fenêtre au moins à moitié observée : quelques séances ne suffisent pas à juger.
    worst = (100 * zero.rolling(WINDOW, min_periods=WINDOW // 2).mean()).max()
    bad = worst[worst > limit]
    if len(bad):
        detail = ", ".join(f"{t} ({v:.0f} %)" for t, v in bad.sort_index().items())
        raise Refus(f"prix répété d'une séance à l'autre plus de {limit:g} % du temps sur une "
                    f"fenêtre de {WINDOW} séances : {detail}. Volatilité faussement basse ; à "
                    "décider avant de calculer.")
    if worst.isna().all():
        return ""
    return (f" Prix répétés d'une séance à l'autre : au plus {worst.max():.0f} % d'une fenêtre "
            f"({worst.idxmax()}), seuil {limit:g} %.")


def load_inputs(snapshot: str, root: Path, threshold: int, declared_empty: set[str],
                repeated_limit: float = 25.0) -> dict:
    raw = pl.load_snapshot(snapshot, root)  # empreinte vérifiée
    manifest = next(m for m in pl.list_snapshots(root) if m.name == snapshot)
    check = check_raw_prices(raw, threshold, declared_empty)
    raw, ignored = ignore_before_listing(raw)  # après le contrôle, avant les deux nettoyages
    check += ignored + check_repeated_prices(raw, repeated_limit)
    if not manifest.constituents:
        raise Refus(f"le manifest de {snapshot} ne nomme aucun snapshot de constituants.")
    path = root / "data" / "snapshots" / f"{manifest.constituents}.csv"
    constituents = pl.get_sp500_constituents(snapshot=path)
    selectors = {u: pl.StratifiedBySector(n, seed=SEED) for u, n in UNIVERSES.items()}
    tickers = {u: s.select(constituents) for u, s in selectors.items()}
    absent = sorted({t for chosen in tickers.values() for t in chosen} - set(raw.columns))
    if absent:
        raise Refus(f"titres des univers absents du snapshot : {', '.join(absent)}")
    return {"raw": raw, "manifest": manifest, "check": check, "selectors": selectors,
            "tickers": tickers,
            "constituents_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


# --------------------------------------------------------------------------- #
#  Calcul d'une partie                                                         #
# --------------------------------------------------------------------------- #
def _table(frame: pd.DataFrame) -> dict:
    """DataFrame -> dict JSON (NaN -> null)."""
    values = [[None if pd.isna(v) else (v.item() if hasattr(v, "item") else v) for v in row]
              for row in frame.itertuples(index=False, name=None)]
    return {"index": list(map(str, frame.index)), "columns": list(map(str, frame.columns)),
            "data": values}


def _frame(table: dict) -> pd.DataFrame:
    return pd.DataFrame(table["data"], index=table["index"], columns=table["columns"])


def _backtests(prices: pd.DataFrame, variants: dict) -> dict:
    config = WalkForwardBacktestConfig(
        estimation_window=WINDOW, holding_period=STEP, transaction_cost_bps=COST_BPS,
        long_only=True, frequency="daily", risk_free_annual=RF)
    return pl.run_oos_benchmark(prices, variants, backtest_config=config)


def traded_per_rebalance(history: pd.DataFrame) -> float:
    """Rotation réelle du moteur (contre les poids dérivés), moyenne par rebalancement, achat
    initial exclu ; NaN s'il n'y a que lui."""
    return float(history.loc[history["rebalance"] == 1, "turnover"].iloc[1:].mean())


def _performance(results: dict) -> pd.DataFrame:
    table = pl.metrics_table(results)[PERF_COLUMNS]
    table[TURNOVER] = pd.Series({k: traded_per_rebalance(r.history) for k, r in results.items()})
    return table.join(pl.weight_stability(results)[["Herfindahl moyen"]])


def compute_part(name: str, inputs: dict, mu_covariance: str, mu_strategies: str) -> dict:
    universe, cleaning, block = name.split("-")
    raw = inputs["raw"][inputs["tickers"][universe]]
    # Seule différence entre « avant » et « après » B-039.
    clean = pl.clean_prices_in_sample if cleaning == BEFORE else pl.clean_prices
    prices = clean(raw)
    if block in ("stats", "ic"):
        returns = pl.compute_returns(prices, "simple", drop="all")
    if block == "stats":
        table = pl.cov_eval_summary(returns, COVARIANCES, window=WINDOW, step=STEP, demean=False)
        table["stabilité"] = pd.Series({
            k: pl.temporal_stability(returns, e, window=WINDOW, step=STEP)
            for k, e in COVARIANCES.items()})
        return {"stats": _table(table[["condition_number", "stabilité", "loglik",
                                       "vol_abs_err"]])}
    if block == "ic":
        rows = {}
        for k, estimator in MEANS.items():
            windows = pl.rolling_mean_eval(returns, estimator, window=WINDOW, step=STEP)
            # La moyenne saute les fenêtres sans IC : on dit sur combien elle porte.
            rows[k] = {"IC": windows["IC"].mean(), "hit_rate": windows["hit_rate"].mean(),
                       "fenêtres avec IC": int(windows["IC"].count()), "fenêtres": len(windows)}
        return {"ic": _table(pd.DataFrame.from_dict(rows, orient="index").astype(object))}

    base = pl.ExperimentConfig(
        universe=inputs["selectors"][universe], frequency="daily", return_mode="simple",
        cov_estimator=pl.LedoitWolfCovariance(), mean_estimator=MEANS["SampleMean"],
        objective="min_variance", optimizer=pl.CVXPYOptimizer(), long_only=True,
        w_max=W_MAX, risk_free_annual=RF)
    if block in ("minvar", "maxsharpe"):
        objective = "min_variance" if block == "minvar" else "max_sharpe"
        base = replace(base, objective=objective, mean_estimator=MU_COVARIANCE[mu_covariance])
        results = _backtests(prices, {k: replace(base, cov_estimator=e)
                                      for k, e in COVARIANCES.items()})
        return {"perf": _table(_performance(results))}
    if block == "utility":
        results = _backtests(prices, {
            f"max_utility / {k}": replace(base, objective="max_utility", mean_estimator=e)
            for k, e in MEANS.items()})
        return {"perf": _table(_performance(results))}

    base = replace(base, mean_estimator=MEANS[MU_STRATEGIES[mu_strategies]])
    results = _backtests(prices, {
        "1/N": replace(base, optimizer=pl.EqualWeightOptimizer()),
        "Variance minimale": base,
        "Parité de risque": replace(base, optimizer=pl.RiskParityOptimizer()),
        "Diversification max": replace(base, optimizer=pl.MaxDiversificationOptimizer()),
        "Mean-Variance (max_utility)": replace(base, objective="max_utility"),
        "Max Sharpe": replace(base, objective="max_sharpe"),
    })
    first = results["1/N"]
    held = first.weights_history.notna().sum(axis=1)
    info = pd.DataFrame([{
        "titres après nettoyage": int(prices.shape[1]),
        "N 1re fenêtre": int(held.iloc[0]), "N dernière fenêtre": int(held.iloc[-1]),
        "début des prix": str(prices.index[0].date()),
        "début hors échantillon": str(first.history.index[0].date()),
        "fin": str(first.history.index[-1].date()), "fenêtres": int(len(held)),
    }], index=[f"{UNIVERSE_LABELS[universe]}, {cleaning.replace('apres', 'après')}"])
    return {"perf": _table(_performance(results)), "info": _table(info)}


# --------------------------------------------------------------------------- #
#  Reprise : une partie par fichier                                            #
# --------------------------------------------------------------------------- #
def _versions() -> str:
    return (f"Python {platform.python_version()}, numpy {np.__version__}, "
            f"pandas {pd.__version__}, cvxpy {cvxpy.__version__}, clarabel {clarabel.__version__}")


def parts_key(inputs: dict, mu_covariance: str, mu_strategies: str) -> str:
    digest = hashlib.sha256()
    for text in (inputs["manifest"].sha256, inputs["constituents_sha256"], mu_covariance,
                 mu_strategies, _versions()):
        digest.update(text.encode() + b"\0")
    for path in [Path(__file__).resolve(), *sorted((REPO / "portfolio_lab").glob("*.py"))]:
        digest.update(path.name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()[:16]


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
#  Markdown                                                                    #
# --------------------------------------------------------------------------- #
def markdown_table(frame: pd.DataFrame, first_column: str = "") -> str:
    """Table Markdown (`DataFrame.to_markdown` demande `tabulate`, pas toujours installé)."""
    rows = [[first_column, *map(str, frame.columns)],
            ["---"] + ["---:"] * frame.shape[1]]
    rows += [[str(i), *map(str, values)]
             for i, values in zip(frame.index, frame.itertuples(index=False, name=None))]
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def _number(value, digits: int, *, signed: bool = False) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{value:{'+' if signed else ''}.{digits}f}"


def compare(before: pd.DataFrame, after: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Colonnes avant / après / écart (après − avant) pour `columns` = (nom, libellé, décimales)."""
    out = pd.DataFrame(index=after.index)
    for column, label, digits in columns:
        a, b = before[column].astype(float), after[column].astype(float)
        out[f"{label} avant"] = [_number(v, digits) for v in a]
        out[f"{label} après"] = [_number(v, digits) for v in b]
        out[f"{label} écart"] = [_number(v, digits, signed=True) for v in b - a]
    return out


def _spread(before: pd.DataFrame, after: pd.DataFrame, columns: list) -> str:
    """Étendue (max − min) entre les lignes, avant et après."""
    out = pd.DataFrame(
        {f"{when}": [_number(float(t[c].max() - t[c].min()), d) for c, _, d in columns]
         for when, t in (("avant", before), ("après", after))},
        index=[label for _, label, _ in columns])
    return markdown_table(out, "Étendue (max − min)")


def _ranges(parts: dict) -> pd.DataFrame:
    """Les quatre lignes du tableau du README : min – max sur les deux univers."""
    groups = {
        "Max Diversification / Risk Parity": ["Diversification max", "Parité de risque"],
        "Équipondéré 1/N": ["1/N"],
        "Min Variance": ["Variance minimale"],
        "Max Sharpe / Mean-Variance": ["Max Sharpe", "Mean-Variance (max_utility)"],
    }
    rows = {}
    for label, names in groups.items():
        row = {}
        for cleaning, title in ((BEFORE, "avant"), (AFTER, "après")):
            tables = [_frame(parts[f"{u}-{cleaning}-strategies"]["perf"]).loc[names]
                      for u in UNIVERSES]
            if label == "Max Sharpe / Mean-Variance":
                tables.append(_frame(parts[f"mu-{cleaning}-utility"]["perf"]))
            values = pd.concat(tables)["Sharpe"].astype(float)
            row[title] = f"{_number(values.min(), 2)} – {_number(values.max(), 2)}"
        rows[label] = row
    return pd.DataFrame(rows).T


def _commit() -> str:
    def git(*args):
        return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True,
                              text=True).stdout.strip()
    try:
        head = git("rev-parse", "HEAD")
        dirty = git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.CalledProcessError):
        return "inconnu (pas de dépôt git)"
    return head + (" + modifications NON commitées" if dirty else "")


def is_simulated(manifest) -> bool:
    return manifest.source != "yfinance"


def default_output(root: Path, manifest) -> Path:
    mark = "__SIMULE" if is_simulated(manifest) else ""
    return root / "results" / f"recalcul_readme__{manifest.name}{mark}.md"


def render(inputs: dict, parts: dict, mu_covariance: str, mu_strategies: str,
           threshold: int) -> str:
    manifest = inputs["manifest"]
    mark = f" — {SIMULATED}" if is_simulated(manifest) else ""
    out: list[str] = []

    def title(level: int, text: str):
        out.append(f"{'#' * level} {text}{mark}")

    title(1, "Recalcul des chiffres du README")
    if mark:
        out.append(f"> **{SIMULATED}** (source du snapshot : `{manifest.source}`). Aucun chiffre "
                   "de ce fichier n'est un résultat.")
    settings = {
        "Snapshot de prix": f"`{manifest.name}` (source {manifest.source}, "
                            f"{manifest.shape[1]} titres, {manifest.shape[0]} séances, "
                            f"{manifest.start} → {manifest.end})",
        "Empreinte SHA-256 des prix": f"`{manifest.sha256}`",
        "Constituants": f"`{manifest.constituents}`, SHA-256 du fichier "
                        f"`{inputs['constituents_sha256']}`",
        "Commit du code": f"`{_commit()}`",
        "Bibliothèques": _versions(),
        "Univers Σ / μ": " ; ".join(describe(inputs["selectors"][u]) for u in UNIVERSES),
        "Fenêtre / détention": f"{WINDOW} / {STEP} séances, quotidien",
        "Coûts / taux sans risque": f"{COST_BPS:g} bps / {RF * 100:g} %",
        "Portefeuille": f"long seulement, poids ≤ {W_MAX * 100:g} %, rendements simples, "
                        "CVXPYOptimizer (CLARABEL), aversion au risque 3",
        "μ du run Σ (max Sharpe)": describe(MU_COVARIANCE[mu_covariance]),
        "μ des stratégies": MU_STRATEGIES[mu_strategies],
        "Σ des stratégies": "Ledoit-Wolf",
        "Estimateurs μ": " ; ".join(f"{k} = {describe(v)}" for k, v in MEANS.items()),
        "Estimateurs Σ": " ; ".join(f"{k} = {describe(v)}" for k, v in COVARIANCES.items()),
        "Seuil d'absence": f"{threshold} séances",
        "Avant / après B-039": "`clean_prices_in_sample` / `clean_prices`, même snapshot, "
                               "mêmes réglages",
    }
    out.append(markdown_table(pd.DataFrame({"Valeur": settings}), "Réglage"))
    out.append(inputs["check"])

    title(2, "0. Univers et périodes")
    out.append(markdown_table(pd.concat(
        [_frame(parts[f"{u}-{c}-strategies"]["info"]) for u in UNIVERSES
         for c in (BEFORE, AFTER)]), "Univers"))
    out.append("Avant et après ne couvrent pas forcément les mêmes dates ni les mêmes titres. "
               "Chaque « écart » (après − avant) est l'effet total du nettoyage : titres ajoutés, "
               "mais aussi date de départ différente, donc tout le calendrier de rebalancement "
               "décalé. Il ne mesure pas les seuls titres ajoutés.")

    def pair(universe, block, key):
        return (_frame(parts[f"{universe}-{BEFORE}-{block}"][key]),
                _frame(parts[f"{universe}-{AFTER}-{block}"][key]))

    title(2, "1. IC de Spearman des estimateurs de μ (univers μ)")
    before, after = pair("mu", "ic", "ic")
    ic = compare(before, after, [("IC", "IC", 4), ("hit_rate", "Signes justes", 3)])
    for when, table in (("avant", before), ("après", after)):
        ic[f"Fenêtres avec IC {when}"] = [
            f"{int(k)}/{int(n)}" for k, n in zip(table["fenêtres avec IC"], table["fenêtres"])]
    out.append(markdown_table(ic, "Estimateur"))
    out.append("L'IC n'est pas défini quand μ est identique pour tous les titres (James-Stein qui "
               "rétrécit totalement vers la moyenne) : la moyenne ne porte que sur les fenêtres "
               "comptées ci-dessus. « n/a » : aucune.")

    perf = [("Sharpe", "Sharpe", 3), ("CAGR (%)", "CAGR %", 2),
            ("Vol annualized (%)", "Vol %", 2), ("Fallback count", "Replis", 0)]
    rotation = (TURNOVER, "Rotation par rebalancement", 4)
    title(2, "2. Sharpe hors échantillon par stratégie (Σ = Ledoit-Wolf)")
    for universe in UNIVERSES:
        title(3, f"Stratégies, {UNIVERSE_LABELS[universe]}")
        out.append(markdown_table(compare(*pair(universe, "strategies", "perf"),
                                          perf + [rotation]), "Stratégie"))
    title(3, "max_utility selon μ, univers μ")
    out.append(markdown_table(compare(*pair("mu", "utility", "perf"), perf + [rotation]),
                              "Stratégie"))
    title(3, "Étendue des Sharpe (tableau du README)")
    out.append(markdown_table(_ranges(parts), "Stratégie"))
    out.append("Étendue sur les deux univers de ce recalcul (et les 5 μ pour la dernière ligne). "
               "Non comparable aux fourchettes de juin, tirées de runs d'univers et de périodes "
               "différents.")

    title(2, "3. Effet de l'estimateur de Σ (univers Σ)")
    sigma_columns = perf[1:3] + perf[:1] + [rotation, ("Herfindahl moyen", "Herfindahl", 4),
                                            perf[3]]
    for block, label in (("minvar", "Variance minimale"), ("maxsharpe", "Max Sharpe")):
        before, after = pair("sigma", block, "perf")
        title(3, f"{label} : on ne change que Σ")
        out.append(markdown_table(compare(before, after, sigma_columns), "Σ"))
        out.append(_spread(before, after, [("CAGR (%)", "CAGR %", 2),
                                           ("Vol annualized (%)", "Vol %", 2),
                                           ("Sharpe", "Sharpe", 3)]))
    out.append("Rotation par rebalancement : montants échangés par le moteur, contre les poids "
               "dérivés, achat initial exclu. Elle ne se compare ni à l'« Average turnover » des "
               "rapports de juin (une moyenne par séance), ni à celui des moteurs actuels (par "
               "rebalancement, achat initial compris).")
    title(3, "Qualité statistique de Σ (moyenne des fenêtres)")
    out.append(markdown_table(compare(*pair("sigma", "stats", "stats"), [
        ("condition_number", "Conditionnement", 1), ("stabilité", "Instabilité", 4),
        ("loglik", "Log-vraisemblance", 2), ("vol_abs_err", "Erreur de vol", 5)]), "Σ"))
    out.append("Log-vraisemblance : quand le nombre de titres change d'une fenêtre à l'autre, "
               "elle ne se compare qu'entre estimateurs d'une même colonne.")
    return "\n\n".join(out) + "\n"


# --------------------------------------------------------------------------- #
#  Ligne de commande                                                           #
# --------------------------------------------------------------------------- #
def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--snapshot", required=True, help="nom, ex. yfinance_2026-12-30")
    parser.add_argument("--root", type=Path, default=REPO, help="racine des données")
    parser.add_argument("--sortie", type=Path, help="fichier Markdown (défaut : results/…)")
    parser.add_argument("--cache", type=Path, help="dossier des parties (défaut : results/…)")
    parser.add_argument("--partie", action="append", choices=PARTS,
                        help="ne calculer que cette partie (répétable), sans écrire le Markdown")
    parser.add_argument("--mu-covariance", choices=MU_COVARIANCE, default="ewma-0.97")
    parser.add_argument("--mu-strategies", choices=MU_STRATEGIES, default="sample")
    parser.add_argument("--seuil-absence", type=int, default=20,
                        help="séances d'absence tolérées (20)")
    parser.add_argument("--seuil-prix-repetes", type=float, default=25.0,
                        help="part tolérée de prix répétés dans une fenêtre, en %% (25)")
    parser.add_argument("--sans-cotation", action="append", default=[], metavar="TITRE",
                        help="titre entièrement vide à accepter (répétable)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        inputs = load_inputs(args.snapshot, args.root, args.seuil_absence,
                             set(args.sans_cotation), args.seuil_prix_repetes)
    except (Refus, FileNotFoundError, ValueError) as exc:  # intégrité : ValueError
        print(f"REFUS : {exc}", file=sys.stderr)
        return 2

    cache = args.cache or args.root / "results" / "recalcul_parts"
    folder = cache / parts_key(inputs, args.mu_covariance, args.mu_strategies)
    parts = {}
    for name in args.partie or PARTS:
        path = folder / f"{name}.json"
        if not path.is_file():
            print(f"calcul : {name}", flush=True)
            result = compute_part(name, inputs, args.mu_covariance, args.mu_strategies)
            _write(path, json.dumps(result, ensure_ascii=False, indent=1))
        else:
            print(f"repris : {name}", flush=True)
        parts[name] = json.loads(path.read_text(encoding="utf-8"))
    if args.partie:
        return 0

    out = args.sortie or default_output(args.root, inputs["manifest"])
    _write(out, render(inputs, parts, args.mu_covariance, args.mu_strategies,
                       args.seuil_absence))
    mark = f" ({SIMULATED})" if is_simulated(inputs["manifest"]) else ""
    print(f"écrit : {out}{mark}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
