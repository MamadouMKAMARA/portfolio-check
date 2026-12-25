"""Moteur walk-forward hors échantillon partagé (ADR 0001, B-020).

Module neutre : il n'importe ni `backtest`, ni `markowitz`, ni `cov_eval`, qui en sont les
façades et les utilisateurs.
"""
from __future__ import annotations

import pandas as pd


def iter_windows(returns: pd.DataFrame, window: int, step: int, *, min_test_len: int):
    """Itère `(date, train, test)` sur les fenêtres hors échantillon.

    Les actifs sont sélectionnés PAR FENÊTRE et sur l'estimation seule : on garde ceux sans
    NaN sur `train`. Rien de ce qui suit la date de décision n'entre dans ce choix (B-021,
    audit F4). `test` a les mêmes colonnes que `train` ; ses NaN sont laissés visibles et
    traités en aval (`run_windows` pour un portefeuille, les évaluations pour une mesure).
    Une fenêtre sans actif, ou de moins de `min_test_len` observations de test, est sautée.
    Attention : une ligne entièrement NaN dans des rendements fournis fait sauter, sans
    avertissement, toutes les fenêtres dont le `train` la contient.
    """
    for start in range(window, len(returns), step):
        train = returns.iloc[start - window:start].dropna(axis=1, how="any")
        # `thresh=0` ne retire rien : `dropna` ne sert qu'à garder l'agencement mémoire d'avant
        # B-021. Sans lui, sous pandas 2 les résultats sans NaN changent aux derniers bits
        # (aucun effet sous pandas 3).
        test = returns.iloc[start:start + step][train.columns].dropna(axis=1, thresh=0)
        if train.shape[1] == 0 or len(test) < min_test_len:
            continue
        yield test.index[0], train, test


# Rotation en dessous de laquelle rien n'est échangé : bruit d'arrondi, pas un rebalancement.
_NO_TRADE = 1e-12


def _hold(test: pd.DataFrame, weights: pd.Series, prev: pd.Series, nav: float,
          cost_rate: float):
    """Achète `weights` puis garde les quantités fixes sur la fenêtre de test.

    La valeur, 1 au rebalancement, est `(1 − Σw) + Σ wᵢ·Π(1+rᵢ)` : le premier terme est de la
    trésorerie à 0 %. La rotation est comptée contre `prev` (les poids dérivés de la fenêtre
    précédente) ; son coût est retiré du rendement du premier jour, sans effet sur la dérive.
    Rend `(rendements, rotation, NAV, nav finale, poids dérivés)`.
    """
    turnover = float((weights - prev.reindex(weights.index).fillna(0.0)).abs().sum())
    if turnover <= _NO_TRADE:
        turnover = 0.0
    growth = (1.0 + test[weights.index]).cumprod()
    value = 1.0 - float(weights.sum()) + growth @ weights
    if not (value > 0).all():
        raise ValueError(f"valeur du portefeuille nulle ou négative pendant la détention "
                         f"commencée le {test.index[0]}")
    period = value / value.shift(1, fill_value=1.0) - 1.0
    drifted = weights * growth.iloc[-1] / value.iloc[-1]
    if cost_rate:
        period.iloc[0] -= turnover * cost_rate
    path = []
    for r in period:
        nav *= 1.0 + r
        path.append(nav)
    return period, turnover, path, nav, drifted


def run_windows(windows, weights_fn, *, cost_rate: float, benchmark_fn=None):
    """Boucle de portefeuille : poids, turnover, coûts, NAV et historique.

    `windows` vient de `iter_windows`. `weights_fn(train, prev)` rend `(poids, repli)` :
    `prev` est le portefeuille détenu au moment de décider (vide à la première fenêtre) : les
    poids précédents APRÈS dérive, pas les cibles. Les rendre tels quels, c'est ne rien
    échanger. `repli` vaut 0 ou 1.
    `benchmark_fn(train)` rend les poids du benchmark, qui dérive et paie les coûts de même.
    Entre deux rebalancements les quantités sont fixes (B-056, cf. `_hold`) ; une valeur de
    portefeuille nulle ou négative lève `ValueError`.

    `weights_history` garde les poids CIBLES, et `history["leverage"]` est Σ|wᵢ| de ces cibles,
    pas celui des poids dérivés en cours de fenêtre.
    Les politiques d'échec et de normalisation appartiennent aux façades : aucune erreur
    n'est interceptée ici.

    Un rendement manquant pendant la détention vaut 0, comme un prix gelé (même convention
    que le `ffill`). `history["missing_test"]` compte, au premier jour de la fenêtre, les
    valeurs ainsi remplacées parmi tous les actifs retenus (quel que soit leur poids ; une
    seule fois même avec un benchmark).

    Renvoie `(history, weights_history)`, ou `None` s'il n'y a aucune fenêtre.
    """
    nav = benchmark_nav = 1.0
    prev = pd.Series(dtype=float)
    prev_benchmark = pd.Series(dtype=float)
    frames, weight_rows = [], []

    for date, train, test in windows:
        missing = int(test.isna().to_numpy().sum())
        if missing:
            test = test.fillna(0.0)
        weights, fallback = weights_fn(train, prev)
        benchmark = benchmark_fn(train) if benchmark_fn is not None else None

        period, turnover, path, nav, drifted = _hold(test, weights, prev, nav, cost_rate)
        frame = pd.DataFrame({"strategy_return": period, "turnover": 0.0, "rebalance": 0,
                              "fallback": 0, "missing_test": 0,
                              "leverage": float(weights.abs().sum()), "strategy_nav": path})
        frame.iloc[0, frame.columns.get_loc("turnover")] = turnover
        frame.iloc[0, frame.columns.get_loc("rebalance")] = 1
        frame.iloc[0, frame.columns.get_loc("fallback")] = fallback
        frame.iloc[0, frame.columns.get_loc("missing_test")] = missing
        if benchmark is not None:
            period, turnover, path, benchmark_nav, prev_benchmark = _hold(
                test, benchmark, prev_benchmark, benchmark_nav, cost_rate)
            frame["benchmark_return"] = period
            frame["benchmark_turnover"] = 0.0
            frame.iloc[0, frame.columns.get_loc("benchmark_turnover")] = turnover
            frame["benchmark_nav"] = path

        frames.append(frame)
        weight_rows.append(pd.DataFrame([weights], index=[date]))
        prev = drifted

    if not frames:
        return None
    return pd.concat(frames).sort_index(), pd.concat(weight_rows).sort_index()
