"""B-039 : `clean_prices` ne regarde pas le futur.

Propriété centrale : à une date `t`, modifier, effacer ou ajouter des prix POSTÉRIEURS ne change
ni les titres disponibles, ni leurs prix nettoyés, ni les décisions du moteur. Données
synthétiques à graine fixe, sans réseau.
"""
from __future__ import annotations

import ast
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import portfolio_lab as pl
from outil import calculs
from portfolio_lab.backtest import WalkForwardBacktestConfig
from portfolio_lab.markowitz import markowitz_walk_forward

ROOT = Path(__file__).resolve().parents[1]
N_ROWS, WINDOW, STEP = 300, 60, 20
LATE_ROW = 10     # LATE : introduit tôt, 3 % de manquants, donc gardé par l'ancien filtre
NEW_ROW = 100     # NEW : introduit en cours de période, écarté par l'ancien filtre
GONE_ROW = 200    # GONE : disparaît, écarté d'avance par l'ancien filtre
HOLES = (40, 41, 150)   # trous isolés de HOLE
FULL = ["A", "B", "C", "D"]
CUTS = (121, 161, 221)  # lignes de prix, chacune sur une date de rebalancement


def make_raw() -> pd.DataFrame:
    """Prix bruts : quatre titres complets, un tardif, un nouveau, un radié, un troué."""
    names = [*FULL, "LATE", "NEW", "GONE", "HOLE"]
    rng = np.random.default_rng(39)
    returns = rng.normal(0.0004, 0.01, (N_ROWS, len(names)))
    raw = pd.DataFrame(100.0 * np.exp(returns.cumsum(axis=0)), columns=names,
                       index=pd.bdate_range("2021-01-04", periods=N_ROWS))
    raw.iloc[:LATE_ROW, raw.columns.get_loc("LATE")] = np.nan
    raw.iloc[:NEW_ROW, raw.columns.get_loc("NEW")] = np.nan
    raw.iloc[GONE_ROW:, raw.columns.get_loc("GONE")] = np.nan
    raw.iloc[list(HOLES), raw.columns.get_loc("HOLE")] = np.nan
    return raw


def _changed(raw: pd.DataFrame, cut: int) -> pd.DataFrame:
    out = raw.copy()
    out.iloc[cut:] = out.iloc[cut:].to_numpy()[::-1] * 3.0
    return out


def _erased(raw: pd.DataFrame, cut: int) -> pd.DataFrame:
    out = raw.copy()
    out.iloc[cut:, [0, 1]] = np.nan          # A et B disparaissent
    return out


def _filled(raw: pd.DataFrame, cut: int) -> pd.DataFrame:
    """Prix ajoutés : GONE continue de coter, un titre inconnu à `cut` apparaît."""
    out = raw.copy()
    out.iloc[cut:, out.columns.get_loc("GONE")] = 50.0 + np.arange(len(raw) - cut)
    out["FUTUR"] = np.nan
    out.iloc[cut + 1:, out.columns.get_loc("FUTUR")] = 10.0 + np.arange(len(raw) - cut - 1)
    return out


def _truncated(raw: pd.DataFrame, cut: int) -> pd.DataFrame:
    return raw.iloc[:cut]


def _extended(raw: pd.DataFrame, cut: int) -> pd.DataFrame:
    """Lignes ajoutées après la fin : trois ans où seuls A et B cotent."""
    index = pd.bdate_range(raw.index[-1] + pd.offsets.BDay(1), periods=750)
    return pd.concat([raw, pd.DataFrame(77.0, index=index, columns=["A", "B"])])


FUTURES = {"modifié": _changed, "effacé": _erased, "ajouté": _filled,
           "tronqué": _truncated, "prolongé": _extended}


def with_rare_titles(raw: pd.DataFrame) -> pd.DataFrame:
    """Ajoute des titres presque toujours absents, qu'un seuil même très large écarterait."""
    out = raw.copy()
    for name, rows in (("UN_JOUR", slice(5, 6)), ("BREF", slice(20, 40)),
                       ("RECENT", slice(len(raw) - 5, None))):
        out[name] = np.nan
        out.iloc[rows, out.columns.get_loc(name)] = 30.0
    return out


def known(panel: pd.DataFrame, cut_date) -> pd.DataFrame:
    """Ce qui est connu strictement avant `cut_date` : titres ayant un prix, et leurs prix."""
    return panel.loc[panel.index < cut_date].dropna(axis=1, how="all")


# --------------------------------------------------------------------------- #
#  La fonction                                                                 #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cut", CUTS)
@pytest.mark.parametrize("future", FUTURES)
def test_future_prices_change_nothing_known_before(future, cut) -> None:
    raw = make_raw()
    date = raw.index[cut]
    got = known(pl.clean_prices(FUTURES[future](raw, cut)), date)
    pd.testing.assert_frame_equal(got, known(pl.clean_prices(raw), date), check_freq=False)


def test_same_titles_and_values_as_with_data_stopped_at_t() -> None:
    """Référence indépendante de `clean_prices` : tout titre ayant coté, dernier prix connu."""
    raw = make_raw()
    for cut in CUTS:
        past = raw.iloc[:cut]
        want = past.dropna(axis=1, how="all").ffill()
        got = known(pl.clean_prices(raw), raw.index[cut])
        pd.testing.assert_frame_equal(got, want, check_freq=False)


def test_title_that_disappears_later_is_kept_before_and_frozen_after() -> None:
    raw = make_raw()
    clean = pl.clean_prices(raw)
    assert "GONE" in clean.columns
    pd.testing.assert_series_equal(clean["GONE"].iloc[:GONE_ROW], raw["GONE"].iloc[:GONE_ROW],
                                   check_freq=False)
    assert (clean["GONE"].iloc[GONE_ROW:] == raw["GONE"].iloc[GONE_ROW - 1]).all()


def test_title_introduced_later_is_kept_without_cutting_the_others() -> None:
    raw = make_raw()
    clean = pl.clean_prices(raw)
    assert list(clean.index) == list(raw.index)      # l'ancien `dropna("any")` perdait 10 lignes
    for ticker, row in (("LATE", LATE_ROW), ("NEW", NEW_ROW)):
        assert clean[ticker].iloc[:row].isna().all()  # jamais de remplissage vers l'arrière
        assert clean[ticker].iloc[row:].notna().all()


def test_no_threshold_on_the_whole_period_even_a_wide_one() -> None:
    """Un titre coté un seul jour sur 1 050 reste : aucun taux de manquants n'est toléré."""
    raw = with_rare_titles(make_raw())
    assert set(pl.clean_prices(raw).columns) == set(raw.columns)
    longer = _extended(raw, 0)
    assert set(pl.clean_prices(longer).columns) == set(raw.columns)
    for cut in CUTS:
        want = raw.iloc[:cut].dropna(axis=1, how="all").ffill()
        assert {"UN_JOUR", "BREF"} <= set(want.columns)
        for panel in (raw, longer):
            got = known(pl.clean_prices(panel), raw.index[cut])
            pd.testing.assert_frame_equal(got, want, check_freq=False)


def test_duplicate_dates_keep_their_order_whatever_the_future() -> None:
    """Une correction ajoutée en fin de fichier : le tri doit garder l'ordre des doublons."""
    base = pd.DataFrame({"A": np.arange(1.0, 301.0)}, index=pd.bdate_range("2021-01-01", periods=300))
    cut = base.index[150]
    for k in range(5, 140, 5):
        past = pd.concat([base.iloc[:150], base.iloc[[k]] * 1.05])
        want = np.insert(base["A"].to_numpy()[:150], k + 1, base["A"].iloc[k] * 1.05)
        for end in (160, 300):
            clean = pl.clean_prices(pd.concat([past, base.iloc[150:end]]))
            np.testing.assert_array_equal(clean.loc[clean.index < cut, "A"], want)


def test_isolated_holes_take_the_last_known_price() -> None:
    raw = make_raw()
    hole = pl.clean_prices(raw)["HOLE"]
    assert (hole.loc[raw.index[[40, 41]]] == raw["HOLE"].iloc[39]).all()
    assert hole.loc[raw.index[150]] == raw["HOLE"].iloc[149]


def test_unsorted_dates_are_sorted_before_filling() -> None:
    """Sans tri préalable, le trou recevrait le prix d'une date postérieure."""
    index = pd.to_datetime(["2024-01-02", "2024-01-04", "2024-01-03"])
    raw = pd.DataFrame({"A": [1.0, 3.0, np.nan]}, index=index)
    assert pl.clean_prices(raw)["A"].to_dict() == dict(
        zip(sorted(index), [1.0, 1.0, 3.0], strict=True))


def test_empty_titles_and_rows_are_removed_and_input_is_untouched() -> None:
    raw = make_raw()
    raw["VIDE"] = np.nan                    # téléchargement échoué
    raw.iloc[:3] = np.nan                   # aucun titre coté
    before = raw.copy()
    clean = pl.clean_prices(raw)
    assert "VIDE" not in clean.columns
    assert clean.index[0] == raw.index[3]
    pd.testing.assert_frame_equal(raw, before)


def test_complete_prices_are_returned_unchanged(prices) -> None:
    pd.testing.assert_frame_equal(pl.clean_prices(prices), prices)


def test_old_threshold_argument_fails_loudly() -> None:
    with pytest.raises(TypeError):
        pl.clean_prices(make_raw(), max_missing=0.05)


# --------------------------------------------------------------------------- #
#  De bout en bout : prix bruts -> nettoyage -> moteurs et évaluations         #
# --------------------------------------------------------------------------- #
# Σ empirique : sur ces rendements indépendants, Ledoit-Wolf donnerait des poids égaux, qui ne
# verraient pas un prix passé modifié.
def _engine_a(prices: pd.DataFrame):
    cfg = pl.ExperimentConfig(cov_estimator=pl.EmpiricalCovariance(), objective="min_variance",
                              optimizer=pl.CVXPYOptimizer(), long_only=True, w_max=0.40,
                              risk_free_annual=0.04)
    return pl.run_walk_forward(prices, cfg, backtest_config=WalkForwardBacktestConfig(
        estimation_window=WINDOW, holding_period=STEP, transaction_cost_bps=10.0))


def _engine_b(prices: pd.DataFrame):
    return markowitz_walk_forward(prices, pl.make_variant("linear", w_max=0.40),
                                  mean_estimator=pl.SampleMean(),
                                  cov_estimator=pl.EmpiricalCovariance(),
                                  window=WINDOW, step=STEP)


@pytest.mark.parametrize("engine", [_engine_a, _engine_b], ids=["A", "B"])
@pytest.mark.parametrize("future", FUTURES)
def test_decisions_and_past_results_do_not_depend_on_the_future(engine, future) -> None:
    raw, cut = make_raw(), CUTS[1]
    if future == "tronqué":                  # le moteur B exige deux jours de détention
        other = _truncated(raw, cut + 2)
    else:
        other = FUTURES[future](raw, cut)
    date = raw.index[cut]
    ref, got = engine(pl.clean_prices(raw)), engine(pl.clean_prices(other))

    # La décision prise à `date` n'utilise que des prix antérieurs : elle est comprise.
    want_w = ref.weights_history.loc[:date].dropna(axis=1, how="all")
    got_w = got.weights_history.loc[:date].dropna(axis=1, how="all")
    assert len(want_w) == 6 and want_w.index[-1] == date
    pd.testing.assert_frame_equal(got_w, want_w)
    assert "GONE" in want_w.columns          # radié plus tard : disponible jusque-là
    assert want_w["NEW"].notna().tolist() == [False] * 5 + [True]   # première fenêtre complète

    past = ref.history.index < date
    pd.testing.assert_frame_equal(got.history.loc[got.history.index < date],
                                  ref.history.loc[past], check_freq=False)


@pytest.mark.parametrize("engine", [_engine_a, _engine_b], ids=["A", "B"])
def test_new_title_enters_the_engine_once_its_history_is_complete(engine) -> None:
    weights = engine(pl.clean_prices(make_raw())).weights_history
    # Décision n° k : 60 rendements, donc un prix dès la ligne 20 k.
    assert weights["NEW"].notna().tolist() == [STEP * k >= NEW_ROW for k in range(len(weights))]


def test_evaluations_do_not_depend_on_the_future() -> None:
    raw, cut = make_raw(), CUTS[1]
    date = raw.index[cut]

    def evaluate(prices):
        rets = pl.compute_returns(pl.clean_prices(prices), "simple", drop="all")
        return (pl.rolling_cov_eval(rets, pl.EmpiricalCovariance(), window=WINDOW, step=STEP),
                pl.rolling_mean_eval(rets, pl.SampleMean(), window=WINDOW, step=STEP))

    ref = evaluate(raw)
    for name in ("modifié", "effacé", "ajouté", "prolongé"):
        for want, got in zip(ref, evaluate(FUTURES[name](raw, cut)), strict=True):
            past = want.loc[want.index < date]
            assert len(past) == 5
            pd.testing.assert_frame_equal(got.loc[got.index < date], past)


# --------------------------------------------------------------------------- #
#  Rendements, usage en échantillon, contrôle de santé                         #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("mode", ["simple", "log"])
def test_compute_returns_can_keep_late_titles(mode) -> None:
    clean = make_raw().ffill()
    strict = pl.compute_returns(clean, mode)
    assert strict.index[0] == clean.index[NEW_ROW + 1]             # défaut inchangé
    pd.testing.assert_frame_equal(pl.compute_returns(clean, mode, drop="any"), strict)
    loose = pl.compute_returns(clean, mode, drop="all")
    assert loose.index[0] == clean.index[1] and loose["NEW"].isna().sum() == NEW_ROW
    pd.testing.assert_frame_equal(loose.loc[strict.index], strict)


def test_compute_returns_rejects_unknown_drop() -> None:
    with pytest.raises(ValueError, match="drop"):
        pl.compute_returns(make_raw(), "simple", drop="non")


def test_in_sample_cleaning_keeps_the_full_period_rule() -> None:
    clean = pl.clean_prices_in_sample(make_raw())
    assert list(clean.columns) == [*FULL, "LATE", "HOLE"]
    assert clean.notna().all().all() and len(clean) == N_ROWS - LATE_ROW


def test_run_experiment_warns_when_late_titles_shorten_the_history() -> None:
    raw = make_raw()
    table = pd.DataFrame({"sector": "S"}, index=raw.columns)
    cfg = pl.ExperimentConfig(universe=pl.AllUniverse(), objective="min_variance", w_max=0.5,
                              optimizer=pl.CVXPYOptimizer())
    with pytest.warns(UserWarning, match=f"{NEW_ROW} dates écartées"):
        pl.run_experiment(cfg, constituents=table, prices=pl.clean_prices(raw))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        res = pl.run_experiment(cfg, constituents=table, prices=pl.clean_prices_in_sample(raw))
    assert len(res.returns) == N_ROWS - LATE_ROW - 1


def test_report_counts_titles_available_at_the_first_window(tmp_path) -> None:
    """8 titres au total, 6 à la première date : le contrôle N×w_max prend 6, pas 8."""
    clean = pl.clean_prices(make_raw())
    text = pl.RunReport("b039", results_dir=str(tmp_path)).capture(
        prices=clean, w_max=0.17).to_markdown()
    assert "6×0.17 = 1.02" in text           # sans LATE ni NEW : dégénéré, donc signalé
    assert "6 disponibles dès la première date" in text


# --------------------------------------------------------------------------- #
#  Outil et exemples                                                           #
# --------------------------------------------------------------------------- #
# L'outil web prépare ses cours dans `outil/calculs.py` : même exigence que les notebooks.
def _outil(raw: pd.DataFrame, frequency: str = "daily") -> tuple[dict, pd.DataFrame]:
    """Résultat de l'outil, et prix que son moteur a reçus."""
    seen = []
    engine = pl.run_oos_benchmark

    def spy(prices, *args, **kwargs):
        seen.append(prices)
        return engine(prices, *args, **kwargs)
    window, step = (WINDOW, STEP) if frequency == "daily" else (12, 5)
    settings = calculs.Reglages(debut="2021-01-04", fin="2030-12-31", univers="tous", plafond=0.40,
                                frequence=frequency, fenetre=window, pas=step)
    table = pd.DataFrame({"sector": "S"}, index=pd.Index(raw.columns, name="ticker"))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pl, "run_oos_benchmark", spy)
        return calculs.calculer(settings, raw, table), seen[0]


def test_outil_decisions_do_not_depend_on_the_future() -> None:
    """Prix et poids montrés avant la coupure : identiques quel que soit le futur."""
    raw, cut = make_raw(), CUTS[1]
    date = raw.index[cut]
    want, prices = _outil(raw)
    n = sum(pd.Timestamp(d) < date for d in want["meta"]["decisions"])
    assert n >= 3 and {"GONE", "NEW", "LATE"} <= set(known(prices, date).columns)
    for name in ("modifié", "effacé", "ajouté", "prolongé"):
        got, other = _outil(FUTURES[name](raw, cut))
        pd.testing.assert_frame_equal(known(other, date), known(prices, date), check_freq=False)
        assert got["meta"]["decisions"][:n] == want["meta"]["decisions"][:n]
        for key, weights in want["poids"].items():
            assert got["poids"][key]["top"][:n] == weights["top"][:n], (name, key)


@pytest.mark.parametrize("frequency", ["daily", "weekly"])
def test_outil_keeps_every_quoted_title(frequency) -> None:
    """Aucun seuil de présence dans l'outil, et historique non tronqué par un titre tardif."""
    raw = with_rare_titles(make_raw())
    result, prices = _outil(raw, frequency)
    pd.testing.assert_frame_equal(prices, pl.resample_prices(raw.ffill(), frequency), check_freq=False)
    if frequency == "daily":
        assert result["meta"]["decisions"][0] == str(raw.index[WINDOW + 1].date())
        assert result["meta"]["titres_debut"] == 6      # titres de la première fenêtre


def _code_cells(name: str) -> list[str]:
    path = ROOT / "notebooks" / f"{name}.ipynb"
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


def _assigns(code: str, variable: str) -> bool:
    return any(isinstance(n, ast.Name) and n.id == variable and isinstance(n.ctx, ast.Store)
               for n in ast.walk(ast.parse(code)))


@pytest.mark.parametrize("name", ["covariance", "return", "markowitz"])
def test_notebook_preparation_filters_no_title(monkeypatch, name) -> None:
    """Exécute la cellule de préparation avec un téléchargement simulé : ses prix sont les prix
    bruts, trous remplis. Une règle recopiée à la main s'y verrait aussi."""
    raw = with_rare_titles(make_raw())
    monkeypatch.setattr(pl, "get_sp500_constituents", lambda *a, **k: pd.DataFrame(
        {"sector": raw.columns}, index=pd.Index(raw.columns, name="ticker")))
    monkeypatch.setattr(pl, "download_prices", lambda tickers, *a: raw[list(tickers)].copy())
    # Seule la préparation définit `prices` (un filtre ajouté plus loin échapperait à ce test).
    cells = [c for c in _code_cells(name) if _assigns(c, "prices")]
    assert len(cells) == 1 and "download_prices" in cells[0]
    space = {"pl": pl, "np": np, "pd": pd, "USE_SYNTHETIC": False, "START": "", "END": ""}
    exec(compile(cells[0], f"{name}.ipynb", "exec"), space)

    assert set(space["universe"]) == set(raw.columns)
    want = raw[list(space["universe"])].ffill()
    pd.testing.assert_frame_equal(space["prices"], want, check_freq=False)
    if "returns" in space:
        assert list(space["returns"].index) == list(raw.index[1:])
        assert list(space["returns"].columns) == list(want.columns)


def test_full_period_cleaning_is_not_used_out_of_sample() -> None:
    """La règle « période entière » reste réservée à `run_experiment` (en échantillon)."""
    name = "clean_prices_in_sample"
    users = {p.name for d in ("portfolio_lab", "outil") for p in (ROOT / d).rglob("*.py")
             if name in p.read_text(encoding="utf-8")}
    assert users == {"data.py", "experiment.py", "__init__.py"}
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert not any(name in block for block in re.findall(r"```python(.*?)```", readme, re.S))

    for path in (ROOT / "notebooks").glob("*.ipynb"):
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
        assert name not in code
        # Panneau à titres tardifs : sans l'un des deux, l'historique de tous est tronqué.
        for call in re.findall(r"compute_returns\(prices.*", code):
            assert 'drop="all"' in call or ".dropna(axis=1)" in call, f"{path.name} : {call}"
