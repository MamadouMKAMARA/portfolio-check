"""`portfolio_lab/markowitz.py` : formulations Markowitz++ (test_pipeline.py §11)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

import portfolio_lab as pl
from portfolio_lab import markowitz


@pytest.fixture(scope="module")
def mu_sigma_lw(rets_full):
    win = rets_full.iloc[-252:]
    return win.mean().values * 252, pl.LedoitWolfCovariance().estimate(win).values * 252


@pytest.mark.parametrize("vname", ["standard", "linear", "operational", "robust", "pp"])
def test_variants_budget_and_w_max(vname, mu_sigma_lw) -> None:
    """Les 5 variantes résolvent ; budget = 1 et w_max respecté (sauf « standard »)."""
    mu, sigma = mu_sigma_lw
    w = pl.make_variant(vname, w_max=0.10).solve(
        mu, sigma, w_prev=np.ones(len(mu)) / len(mu), mu_uncertainty=np.diag(sigma)
    )
    assert abs(w.sum() - 1) < 1e-3
    if vname != "standard":
        assert w.max() <= 0.10 + 1e-4


def test_walk_forward_harness(prices) -> None:
    """Harnais dédié : métriques présentes, turnover de l'opérationnel borné à 0,30."""
    variants = {n: pl.make_variant(n, w_max=0.10) for n in ["standard", "operational", "pp"]}
    res = pl.run_markowitz_benchmark(
        prices, variants, mean_estimator=pl.SampleMean(), cov_estimator=pl.LedoitWolfCovariance(),
        window=252, step=21, tc_bps=10.0, rf_annual=0.04,
    )
    mt = pl.markowitz_metrics_table(res)
    for col in ["Sharpe", "Average turnover", "Cumulative cost (%)", "Max leverage"]:
        assert col in mt.columns, col
    # La borne porte sur les échanges réels, contre les poids dérivés (B-056) ; achat initial exclu.
    history = res["operational"].history
    turnover = history["turnover"].iloc[::21].iloc[1:].max()
    assert turnover <= 0.30 + 1e-3


# --------------------------------------------------------------------------- #
#  Calibration avec séparation calibration / évaluation imposée (B-023)        #
# --------------------------------------------------------------------------- #
SPLIT = "2023-01-02"        # lundi coté : la frontière stricte « < split_date » est observable
WINDOW, STEP = 252, 42


def _calibrate(prices, split_date=SPLIT, template=None):
    return pl.calibrate_markowitzpp(
        prices, template or pl.make_variant("pp"), split_date=split_date,
        mean_estimator=pl.SampleMean(), cov_estimator=pl.LedoitWolfCovariance(),
        params=("gamma_risk",), window=WINDOW, step=STEP, max_passes=1)


@pytest.fixture(scope="module")
def calibration(prices):
    return _calibrate(prices)


def test_calibrate_markowitzpp(calibration) -> None:
    """Résultat complet : pénalité positive, tableau 2×2, scores cohérents avec l'historique."""
    cal = calibration
    assert isinstance(cal, pl.CalibrationResult)
    assert np.isfinite(cal.score) and cal.penalties.gamma_risk > 0
    assert cal.split_date == pd.Timestamp(SPLIT)
    assert list(cal.evaluation.index) == [
        ("défaut", "calibration"), ("défaut", "évaluation"),
        ("calibré", "calibration"), ("calibré", "évaluation")]
    assert {"Sharpe", "Average turnover", "Max drawdown (%)", "Score"} <= set(cal.evaluation)
    assert cal.evaluation.loc[("défaut", "calibration"), "Score"] == cal.history[0][2]
    assert cal.evaluation.loc[("calibré", "calibration"), "Score"] == cal.score
    assert "EN échantillon" in repr(cal)
    with pytest.raises(dataclasses.FrozenInstanceError):
        cal.score = 0.0


def test_calibration_evaluation_rows_match_independent_backtests(prices, calibration) -> None:
    """Lignes « évaluation » : chacune égale un backtest refait à part avec SES pénalités."""
    template = pl.make_variant("pp")
    assert vars(calibration.penalties) != vars(template.penalties)     # sinon test vide
    rets = prices.ffill().pct_change().dropna(how="all")
    rets = rets.iloc[rets.index.searchsorted(pd.Timestamp(SPLIT)) - WINDOW:]
    rows = {}
    for name, penalties in (("défaut", template.penalties), ("calibré", calibration.penalties)):
        res = pl.markowitz_walk_forward(
            prices, pl.MarkowitzPlusPlus(template.constraints, penalties, template.tc_bps),
            mean_estimator=pl.SampleMean(), cov_estimator=pl.LedoitWolfCovariance(),
            window=WINDOW, step=STEP, returns=rets)
        rows[name] = calibration.evaluation.loc[(name, "évaluation")]
        pd.testing.assert_series_equal(rows[name][res.metrics.index], res.metrics,
                                       check_names=False, check_exact=True)
        assert rows[name]["Score"] == pl.default_score(res.metrics)
    assert rows["défaut"]["Sharpe"] != rows["calibré"]["Sharpe"]


def test_calibration_table_counts_fallbacks_and_missing(prices, monkeypatch) -> None:
    """« Replis » et « Manquants » : sommes des colonnes de l'historique, ligne par ligne."""
    real_walk_forward = markowitz.markowitz_walk_forward
    real_returns = markowitz._returns_nan_tolerant
    real_solve = pl.MarkowitzPlusPlus.solve
    failures = {"left": 0}

    def holed_returns(px):
        # Depuis des prix, le ffill ne laisse aucun trou en détention : on les injecte.
        rets = real_returns(px)
        split = rets.index.searchsorted(pd.Timestamp(SPLIT))
        rets.iloc[300, 0] = np.nan                      # 1 en calibration
        rets.iloc[split + 5, :2] = np.nan               # 2 en évaluation
        return rets

    def walk_forward(*args, **kwargs):                  # 1 échec en calibration, 2 ensuite
        failures["left"] = 1 if kwargs["returns"].index.max() < pd.Timestamp(SPLIT) else 2
        return real_walk_forward(*args, **kwargs)

    def solve(self, *args, **kwargs):
        if failures["left"]:
            failures["left"] -= 1
            raise ValueError("échec forcé")
        return real_solve(self, *args, **kwargs)

    monkeypatch.setattr(markowitz, "_returns_nan_tolerant", holed_returns)
    monkeypatch.setattr(markowitz, "markowitz_walk_forward", walk_forward)
    monkeypatch.setattr(pl.MarkowitzPlusPlus, "solve", solve)
    table = _calibrate(prices).evaluation
    for name in ("défaut", "calibré"):
        assert list(table.loc[(name, "calibration"), ["Replis", "Manquants"]]) == [1, 1]
        assert list(table.loc[(name, "évaluation"), ["Replis", "Manquants"]]) == [2, 2]


def test_calibration_history_uses_only_prices_before_split(prices, calibration) -> None:
    """Chaque score de l'historique se rejoue avec les seuls prix antérieurs à split_date."""
    before = prices[prices.index < SPLIT]
    template = pl.make_variant("pp")
    for _, penalties, score in calibration.history:
        opt = pl.MarkowitzPlusPlus(template.constraints, pl.PenaltySet(**penalties),
                                   template.tc_bps)
        res = pl.markowitz_walk_forward(
            before, opt, mean_estimator=pl.SampleMean(),
            cov_estimator=pl.LedoitWolfCovariance(), window=WINDOW, step=STEP)
        assert pl.default_score(res.metrics) == score


def test_calibration_no_leakage(prices, calibration) -> None:
    """Anti-fuite : les prix à partir de split_date (valeurs et NaN) ne pèsent sur rien."""
    rng = np.random.default_rng(0)
    altered = prices.copy()
    future = altered.index >= SPLIT
    shape = altered.loc[future].shape
    noisy = altered.loc[future] * np.exp(rng.normal(0.0, 0.05, shape))
    altered.loc[future] = noisy.mask(rng.random(shape) < 0.02)
    altered.iloc[altered.index.get_loc(pd.Timestamp(SPLIT)), :3] = np.nan

    other = _calibrate(altered)
    assert vars(other.penalties) == vars(calibration.penalties)
    assert other.score == calibration.score
    assert other.history == calibration.history
    rows = (slice(None), "calibration")
    pd.testing.assert_frame_equal(other.evaluation.loc[rows, :],
                                  calibration.evaluation.loc[rows, :], check_exact=True)
    rows = (slice(None), "évaluation")          # sinon le test serait vide
    assert not other.evaluation.loc[rows, :].equals(calibration.evaluation.loc[rows, :])


@pytest.mark.parametrize("split_date", [SPLIT, "2023-01-01"])   # jour coté, puis dimanche
def test_calibration_and_evaluation_dates_are_disjoint(prices, monkeypatch, split_date) -> None:
    """Détentions disjointes ; l'évaluation, faite en dernier, commence à split_date."""
    real = markowitz.markowitz_walk_forward
    calls = []

    def spy(*args, **kwargs):
        res = real(*args, **kwargs)
        calls.append((res.history.index, res.weights_history.index))
        return res

    monkeypatch.setattr(markowitz, "markowitz_walk_forward", spy)
    cal = _calibrate(prices, split_date)
    assert len(calls) == len(cal.history) + 2      # évaluation : défaut et calibré, une fois
    first_day = pd.Timestamp("2023-01-02")
    for held, _ in calls[:-2]:
        assert held.max() < pd.Timestamp(split_date)
        assert held.intersection(calls[-1][0]).empty
    for held, rebalances in calls[-2:]:
        assert held.min() == first_day == rebalances.min()
        assert held.max() == prices.index[-1]


@pytest.mark.parametrize("split_date, match", [
    ("pas une date", "split_date"),
    (None, "split_date"),
    (pd.NaT, "split_date"),
    ("2023-01-02+01:00", "split_date"),
    ("2010-01-01", "hors de l'historique"),
    ("2030-01-01", "hors de l'historique"),
    ("2019-06-03", "avant split_date"),
    ("2025-12-01", "à partir de split_date"),
])
def test_calibration_invalid_split_date(prices, split_date, match) -> None:
    with pytest.raises(ValueError, match=match):
        _calibrate(prices, split_date)


def test_calibration_minimum_lengths(prices) -> None:
    """window + step rendements avant split_date et step à partir de lui : limites exactes."""
    dates = prices.index[1:]                             # dates des rendements
    short = prices.iloc[:1 + WINDOW + 2 * STEP]          # exactement le minimum des deux côtés
    assert np.isfinite(_calibrate(short, dates[WINDOW + STEP]).score)
    with pytest.raises(ValueError, match="avant split_date"):
        _calibrate(short, dates[WINDOW + STEP - 1])
    with pytest.raises(ValueError, match="à partir de split_date"):
        _calibrate(short, dates[WINDOW + STEP + 1])


def test_calibration_split_date_is_required_and_template_untouched(prices) -> None:
    with pytest.raises(TypeError, match="split_date"):
        pl.calibrate_markowitzpp(prices, pl.make_variant("pp"), mean_estimator=pl.SampleMean(),
                                 cov_estimator=pl.LedoitWolfCovariance())
    template = pl.make_variant("pp")
    before = dict(vars(template.penalties))
    cal = _calibrate(prices, template=template)
    assert vars(template.penalties) == before and cal.penalties is not template.penalties


def test_weight_sensitivity(mu_sigma_lw) -> None:
    """Sorties finies et bornées ; la pénalité robuste (kappa_mu) change l'allocation."""
    mu, sigma = mu_sigma_lw
    sr = pl.weight_sensitivity(mu, sigma, pl.make_variant("robust"), pct=0.20)
    sl = pl.weight_sensitivity(mu, sigma, pl.make_variant("linear"), pct=0.20)
    assert 0 <= sr["mean_l1"] <= 2 and 0 <= sl["mean_l1"] <= 2
    assert not np.allclose(sr["base_weights"], sl["base_weights"])


def test_calibration_refuses_a_non_finite_initial_score(prices) -> None:
    """step=1 et window+1 rendements avant la date : une seule fenêtre d'un jour, pas de Sharpe."""
    returns = prices.pct_change().dropna()
    with pytest.raises(ValueError, match="score initial non fini"):
        pl.calibrate_markowitzpp(
            prices, pl.make_variant("linear", w_max=0.40), split_date=returns.index[61],
            mean_estimator=pl.SampleMean(), cov_estimator=pl.LedoitWolfCovariance(),
            window=60, step=1, max_passes=1)


def test_frozen_asset_stops_markowitz_but_estimator_is_outside_the_fallback(prices) -> None:
    """B-046 : l'estimateur est appelé hors du `try` (B-020, 2026-12-22) :
    un titre figé arrête Markowitz++ au lieu d'être un repli compté."""
    px = prices.iloc[:420, :6].copy()
    frozen = px.columns[0]
    px[frozen] = 100.0
    with pytest.raises(ValueError, match=f"variance nulle.*{frozen}"):
        markowitz.markowitz_walk_forward(
            px, pl.make_variant("standard", w_max=0.5), mean_estimator=pl.SampleMean(),
            cov_estimator=pl.ConstantCorrelationCovariance(), window=252, step=63,
        )
