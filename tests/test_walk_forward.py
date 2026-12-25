"""Moteur walk-forward partagé (B-020) : fenêtres, replis, actifs écartés.

Sans solveur : optimiseurs factices et rendements générés par code.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio_lab import backtest as bt
from portfolio_lab import cov_eval
from portfolio_lab.estimators import EmpiricalCovariance, LedoitWolfCovariance, SampleMean
from portfolio_lab.markowitz import default_score, markowitz_walk_forward
from portfolio_lab.mean_eval import rolling_mean_eval
from portfolio_lab.walk_forward import iter_windows

WINDOW, STEP = 20, 5


def make_returns(n: int, tickers=("X", "Y", "Z"), seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0.0004, 0.01, (n, len(tickers))), columns=list(tickers),
                        index=pd.bdate_range("2021-01-04", periods=n))


def test_window_bounds_and_train_strictly_before_test() -> None:
    rets = make_returns(WINDOW + 3 * STEP)
    windows = list(iter_windows(rets, WINDOW, STEP, min_test_len=1))
    assert len(windows) == 3
    for k, (date, train, test) in enumerate(windows):
        start = WINDOW + k * STEP
        pd.testing.assert_frame_equal(train, rets.iloc[start - WINDOW:start])
        pd.testing.assert_frame_equal(test, rets.iloc[start:start + STEP])
        assert date == test.index[0]
        assert train.index.max() < test.index.min()


@pytest.mark.parametrize("tail, min_test_len, kept", [(1, 1, True), (1, 2, False), (2, 2, True)])
def test_short_last_window_follows_min_test_len(tail, min_test_len, kept) -> None:
    rets = make_returns(WINDOW + STEP + tail)
    windows = list(iter_windows(rets, WINDOW, STEP, min_test_len=min_test_len))
    assert len(windows) == 1 + kept
    if kept:
        assert len(windows[-1][2]) == tail


def test_late_asset_enters_once_train_is_complete() -> None:
    rets = make_returns(WINDOW + 4 * STEP)
    rets.iloc[:STEP + 1, 2] = np.nan  # Z coté plus tard
    cols = [list(train.columns) for _, train, _ in iter_windows(rets, WINDOW, STEP, min_test_len=1)]
    assert cols == [["X", "Y"], ["X", "Y"], ["X", "Y", "Z"], ["X", "Y", "Z"]]


def test_no_history_gives_no_window() -> None:
    assert list(iter_windows(make_returns(WINDOW), WINDOW, STEP, min_test_len=1)) == []


def test_rolling_cov_eval_walks_the_windows_once(monkeypatch) -> None:
    calls = []

    def counting(*args, **kwargs):
        calls.append(kwargs)
        return iter_windows(*args, **kwargs)

    monkeypatch.setattr(cov_eval, "iter_windows", counting)
    rets = make_returns(WINDOW + 3 * STEP)
    table = cov_eval.rolling_cov_eval(rets, EmpiricalCovariance(), window=WINDOW, step=STEP)
    assert calls == [{"min_test_len": 2}]
    assert list(table.index) == list(rets.index[WINDOW::STEP])


# --------------------------------------------------------------------------- #
#  Façades : comportement actuel des trois moteurs                             #
# --------------------------------------------------------------------------- #
class _EqualWeight:
    """Optimiseur factice pour B : 1/N, et échec aux appels listés dans `failing`."""

    def __init__(self, failing=()) -> None:
        self.failing, self.calls = failing, 0

    def solve(self, mu, Sigma, **kwargs) -> np.ndarray:
        k = self.calls
        self.calls += 1
        if k in self.failing:
            raise ValueError("échec simulé")
        return np.full(len(mu), 1.0 / len(mu))


class _FailingMean(SampleMean):
    """Estimateur de μ qui échoue au 2e appel."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def estimate(self, returns):
        self.calls += 1
        if self.calls == 2:
            raise ValueError("estimateur en échec")
        return super().estimate(returns)


def _equal(train: pd.DataFrame) -> np.ndarray:
    return np.full(train.shape[1], 1.0 / train.shape[1])


def _run_a(rets: pd.DataFrame, optimize=_equal):
    return bt.walk_forward_backtest(
        rets, optimize, compute_returns_fn=lambda _: rets,
        backtest_config=bt.WalkForwardBacktestConfig(estimation_window=WINDOW,
                                                     holding_period=STEP))


def _run_b(rets: pd.DataFrame, optimizer=None, mean_estimator=None):
    return markowitz_walk_forward(
        rets, optimizer or _EqualWeight(), mean_estimator=mean_estimator or SampleMean(),
        cov_estimator=EmpiricalCovariance(), window=WINDOW, step=STEP, returns=rets)


def test_hole_in_holding_window_keeps_the_asset_in_a_b_and_c() -> None:
    """B-021 (audit F4) : un NaN dans la détention n'écarte plus l'actif à la décision.

    Avant B-021, ce test figeait l'inverse (Z écarté d'avance de la 3e fenêtre).
    """
    rets = make_returns(WINDOW + 3 * STEP)
    rets.iloc[WINDOW + 2 * STEP + 2, 2] = np.nan  # Z, détention de la 3e et dernière fenêtre

    for res in (_run_a(rets), _run_b(rets)):
        assert res.weights_history["Z"].notna().all()
        assert res.weights_history["X"].iloc[-1] == pytest.approx(1.0 / 3.0)

    seen = []

    class Recording(SampleMean):
        def estimate(self, returns):
            seen.append(list(returns.columns))
            return super().estimate(returns)

    rolling_mean_eval(rets, Recording(), window=WINDOW, step=STEP)
    assert seen == [["X", "Y", "Z"]] * 3


# --------------------------------------------------------------------------- #
#  B-021 : anti-fuite, valeurs manquantes                                      #
# --------------------------------------------------------------------------- #
def _rewrite_future(rets: pd.DataFrame, start: int) -> pd.DataFrame:
    """Change tout ce qui est détenu à partir de la ligne `start` : valeurs ET NaN."""
    out = rets.copy()
    out.iloc[start:] = make_returns(len(rets) - start, seed=99).to_numpy() * 3.0
    # X et Z sont complets sur l'estimation de la fenêtre décidée en t.
    out.iloc[start + 3:, 0] = np.nan          # X disparaît : NaN jusqu'à la fin
    out.iloc[start:start + STEP - 1, 2] = np.nan  # Z : majoritairement NaN en détention
    return out


def _inverse_vol(train: pd.DataFrame) -> pd.Series:
    inv = 1.0 / train.std(ddof=1)
    return inv / inv.sum()


class _InverseVariance:
    """Optimiseur factice pour B : poids dépendant des données, sans solveur."""

    def solve(self, mu, Sigma, **kwargs) -> np.ndarray:
        inv = 1.0 / np.diag(Sigma)
        return inv / inv.sum()


@pytest.mark.parametrize("engine", ["A", "B"])
def test_future_never_changes_portfolio_decisions(engine) -> None:
    rets = make_returns(WINDOW + 4 * STEP)
    k = 2
    start = WINDOW + k * STEP

    def run(data):
        trains = []
        if engine == "A":
            def optimize(train):
                trains.append(train.copy())
                return _inverse_vol(train)
            res = _run_a(data, optimize)
        else:
            class Recording(SampleMean):
                def estimate(self, returns):
                    trains.append(returns.copy())
                    return super().estimate(returns)
            res = _run_b(data, _InverseVariance(), Recording())
        return res.weights_history, trains

    weights, trains = run(rets)
    new_weights, new_trains = run(_rewrite_future(rets, start))
    for got, want in zip(new_trains[:k + 1], trains[:k + 1]):
        pd.testing.assert_frame_equal(got, want)
    pd.testing.assert_frame_equal(new_weights.iloc[:k + 1], weights.iloc[:k + 1])


@pytest.mark.parametrize("evaluate, base", [
    (cov_eval.rolling_cov_eval, EmpiricalCovariance), (rolling_mean_eval, SampleMean),
], ids=["cov", "mean"])
def test_future_never_changes_evaluation_train(evaluate, base) -> None:
    rets = make_returns(WINDOW + 4 * STEP)
    k = 2

    def run(data):
        trains = []

        class Recording(base):
            def estimate(self, returns):
                trains.append(returns.copy())
                return super().estimate(returns)

        evaluate(data, Recording(), window=WINDOW, step=STEP)
        return trains

    trains = run(rets)
    new_trains = run(_rewrite_future(rets, WINDOW + k * STEP))
    for got, want in zip(new_trains[:k + 1], trains[:k + 1]):
        pd.testing.assert_frame_equal(got, want)


def _held_returns(weights: pd.Series, block: pd.DataFrame) -> pd.Series:
    """Rendements d'une détention à quantités fixes (B-056), un NaN comptant pour 0."""
    value = 1 - weights.sum() + (1 + block.fillna(0.0)).cumprod() @ weights
    return value / value.shift(1, fill_value=1.0) - 1


@pytest.mark.parametrize("run", [_run_a, _run_b], ids=["A", "B"])
def test_missing_held_returns_count_as_zero_and_are_counted(run) -> None:
    rets = make_returns(WINDOW + 3 * STEP)
    day = WINDOW + STEP + 2                       # 2e fenêtre
    rets.iloc[day, 2] = np.nan                    # Z : un jour
    rets.iloc[day + 1:day + 3, 0] = np.nan        # X : deux jours
    res = run(rets)

    first_days = rets.index[WINDOW::STEP]
    missing = res.history["missing_test"]
    assert missing.sum() == 3
    assert list(missing.loc[first_days]) == [0, 3, 0]

    block = rets.iloc[WINDOW + STEP:WINDOW + 2 * STEP]     # Z puis X à 0 les jours manquants
    want = _held_returns(res.weights_history.iloc[1], block)
    want.iloc[0] -= res.history["turnover"].loc[block.index[0]] * 0.001  # coûts (10 bps)
    np.testing.assert_allclose(res.history["strategy_return"].loc[block.index], want,
                               rtol=0, atol=1e-14)


def test_benchmark_holds_missing_returns_at_zero_too() -> None:
    rets = make_returns(WINDOW + 2 * STEP)
    rets.iloc[WINDOW + 2, 2] = np.nan
    history = _run_a(rets, _inverse_vol).history
    block = rets.iloc[WINDOW:WINDOW + STEP]
    want = _held_returns(pd.Series(1.0 / 3.0, index=block.columns), block)
    want.iloc[0] -= 0.001                                   # achat initial : rotation 1, 10 bps
    np.testing.assert_allclose(history["benchmark_return"].loc[block.index], want,
                               rtol=0, atol=1e-14)
    assert history["missing_test"].sum() == 1     # valeurs de l'univers, pas par portefeuille


def test_holes_in_prices_leave_nothing_missing() -> None:
    """Depuis des prix, le `ffill` des moteurs ne laisse aucun rendement manquant en détention."""
    prices = 100.0 * (1.0 + make_returns(WINDOW + 4 * STEP)).cumprod()
    prices.iloc[WINDOW + STEP - 2:WINDOW + STEP + 3, 2] = np.nan
    a = bt.walk_forward_backtest(prices, _inverse_vol, backtest_config=bt.WalkForwardBacktestConfig(
        estimation_window=WINDOW, holding_period=STEP))
    b = markowitz_walk_forward(prices, _InverseVariance(), mean_estimator=SampleMean(),
                               cov_estimator=EmpiricalCovariance(), window=WINDOW, step=STEP)
    for res in (a, b):
        assert res.history["missing_test"].sum() == 0
        assert res.weights_history.notna().all().all()


class _NdarrayCov(LedoitWolfCovariance):
    """Estimateur de Σ rendant un ndarray, sans étiquettes."""

    def estimate(self, returns):
        return super().estimate(returns).to_numpy()


@pytest.mark.parametrize("hole", [0, 1], ids=["1re-colonne", "milieu"])
@pytest.mark.parametrize("name", ["cov", "cov-ndarray", "mean"])
def test_evaluation_estimates_on_all_and_measures_on_observed(name, hole) -> None:
    rets = make_returns(WINDOW + STEP)
    rets.iloc[WINDOW + 2, hole] = np.nan
    kept = [c for i, c in enumerate(rets.columns) if i != hole]
    train, test = rets.iloc[:WINDOW], rets.iloc[WINDOW:][kept]
    if name.startswith("cov"):
        estimator = _NdarrayCov() if name == "cov-ndarray" else LedoitWolfCovariance()
        row = cov_eval.rolling_cov_eval(rets, estimator, window=WINDOW, step=STEP).iloc[0]
        full = LedoitWolfCovariance().estimate(train)
        sub = full.loc[kept, kept]
        assert row["loglik"] == pytest.approx(cov_eval.gaussian_loglik(test, sub))
        assert row["rmse_cov"] == pytest.approx(cov_eval.rmse_cov(sub, test.cov().values))
        assert row["vol_pred"] == pytest.approx(np.sqrt(sub.to_numpy().sum()) / 2)
        assert row["realized_vol"] == pytest.approx(test.mean(axis=1).std(ddof=1))
        assert row["condition_number"] == pytest.approx(cov_eval.condition_number(full))
    else:
        row = rolling_mean_eval(rets, SampleMean(), window=WINDOW, step=STEP).iloc[0]
        mu = train[kept].mean().to_numpy()
        assert row["rmse"] == pytest.approx(np.sqrt(np.mean((mu - test.mean().to_numpy()) ** 2)))
        assert row["realized_vol"] == pytest.approx(test.mean(axis=1).std(ddof=1))


@pytest.mark.parametrize("evaluate, estimator", [
    (cov_eval.rolling_cov_eval, EmpiricalCovariance), (rolling_mean_eval, SampleMean),
], ids=["cov", "mean"])
def test_evaluation_window_with_no_observed_asset_is_dropped_with_a_warning(
        evaluate, estimator) -> None:
    rets = make_returns(WINDOW + 3 * STEP)
    rets.iloc[WINDOW + 2 * STEP + 1, :] = np.nan  # dernière fenêtre : aucun actif observé
    first_days = rets.index[WINDOW::STEP]
    with pytest.warns(RuntimeWarning, match=str(first_days[2].date())):
        table = evaluate(rets, estimator(), window=WINDOW, step=STEP)
    assert list(table.index) == list(first_days[:2])


def test_estimator_error_propagates_in_b_and_is_a_fallback_in_a() -> None:
    rets = make_returns(WINDOW + 3 * STEP)
    with pytest.raises(ValueError, match="estimateur en échec"):
        _run_b(rets, mean_estimator=_FailingMean())

    estimator = _FailingMean()

    def optimize(train):
        estimator.estimate(train)
        return _equal(train)

    res = _run_a(rets, optimize)
    assert res.metrics["Fallback count"] == 1


def test_average_turnover_counts_zero_turnover_windows_in_a_and_b() -> None:
    """Une définition pour A et B : somme / TOUTES les fenêtres, turnover nul compris."""
    rets = make_returns(WINDOW + 4 * STEP)
    # Seul l'achat initial échange : ensuite l'optimiseur échoue et le repli garde l'allocation
    # précédente, donc rien n'est échangé (un 1/N, lui, rebalance puisque les poids dérivent).
    calls = []

    def once(train):
        calls.append(1)
        if len(calls) > 1:
            raise ValueError("échec simulé")
        return _equal(train)

    a = bt.walk_forward_backtest(
        rets, once, compute_returns_fn=lambda _: rets,
        backtest_config=bt.WalkForwardBacktestConfig(estimation_window=WINDOW,
                                                     holding_period=STEP, fallback="previous"))
    b = _run_b(rets, _EqualWeight(failing=(1, 2, 3)))
    for res in (a, b):
        assert int((res.history["turnover"] > 1e-12).sum()) == 1
        assert res.metrics["Average turnover"] == pytest.approx(1.0 / 4)
    assert a.metrics["Average daily turnover"] == pytest.approx(1.0 / len(a.history))
    assert a.metrics["Rebalance count"] == 4      # A compte toutes les fenêtres
    assert b.metrics["Rebalances"] == 1           # B, celles qui échangent


def test_average_turnover_is_undefined_on_a_slice_without_rebalance() -> None:
    history = _run_a(make_returns(WINDOW + 2 * STEP)).history.iloc[1:STEP]
    assert history["rebalance"].sum() == 0
    assert np.isnan(bt.performance_summary(history, 252)["Average turnover"])


def test_default_score_reads_average_turnover_with_untraded_windows() -> None:
    """Fenêtres sans échange (repli) : « Weight stability (Δw) » les ignore, le score non."""
    m = _run_b(make_returns(WINDOW + 4 * STEP), _EqualWeight(failing=(1, 2, 3))).metrics
    assert m["Average turnover"] == pytest.approx(0.25)
    assert m["Weight stability (Δw)"] == pytest.approx(1.0)
    assert default_score(m) == pytest.approx(
        m["Sharpe"] - 0.5 * 0.25 - 0.25 * abs(m["Max drawdown (%)"]) / 100)


def test_b_fallbacks_are_counted_on_the_first_day_of_the_window() -> None:
    rets = make_returns(WINDOW + 4 * STEP)
    res = _run_b(rets, _EqualWeight(failing=(0, 2)))
    history = res.history
    assert history["fallback"].sum() == 2 == res.metrics["Fallback count"]
    assert list(history.index[history["fallback"] == 1]) == [rets.index[WINDOW],
                                                             rets.index[WINDOW + 2 * STEP]]
    assert _run_b(rets).history["fallback"].sum() == 0
