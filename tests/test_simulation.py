"""B-045 : bootstrap par blocs de rendements joints (`portfolio_lab/simulation.py`)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio_lab.simulation import block_indices, recenter_returns, simulate_portfolio
from portfolio_lab.walk_forward import iter_windows, run_windows


def make_returns(t: int = 400, n: int = 3, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    common = rng.normal(0.0005, 0.01, (t, 1))
    return pd.DataFrame(common + rng.normal(0, 0.01, (t, n)), columns=list("ABCDEFGH")[:n],
                        index=pd.bdate_range("2015-01-05", periods=t))


def equal(returns: pd.DataFrame) -> pd.Series:
    return pd.Series(1 / returns.shape[1], index=returns.columns)


# --- tirage des blocs --------------------------------------------------------
def test_block_of_one_is_the_iid_draw():
    idx = block_indices(50, 30, 7, block_length=1, seed=42)
    assert np.array_equal(idx, np.random.default_rng(42).integers(0, 50, (7, 30)))


def test_blocks_are_consecutive_and_wrap_around():
    idx = block_indices(10, 12, 200, block_length=5, seed=0)
    assert idx.shape == (200, 12)
    steps = np.diff(idx, axis=1) % 10
    inside = [k for k in range(11) if k % 5 != 4]  # la jonction tombe après 5 et 10 jours
    assert (steps[:, inside] == 1).all()
    assert not (steps[:, [4, 9]] == 1).all()
    assert ((idx[:, :-1] == 9) & (idx[:, 1:] == 0)).any()  # repasse de la fin au début
    assert set(np.unique(idx)) == set(range(10))


def test_every_date_is_equally_likely():
    counts = np.bincount(block_indices(20, 40, 5000, block_length=7, seed=3).ravel(), minlength=20)
    assert counts / counts.mean() == pytest.approx(np.ones(20), abs=0.05)


@pytest.mark.parametrize("kwargs", [
    {"block_length": 0}, {"block_length": 51}, {"block_length": 2.5}, {"horizon": 0},
    {"n_paths": 0}])
def test_bad_block_arguments(kwargs):
    args = {"n_obs": 50, "horizon": 10, "n_paths": 4, "block_length": 5, "seed": 0, **kwargs}
    with pytest.raises(ValueError):
        block_indices(**args)


def test_autocorrelation_survives_blocks_but_not_iid():
    rng = np.random.default_rng(5)
    x = np.zeros(4000)
    for t in range(1, len(x)):
        x[t] = 0.6 * x[t - 1] + rng.normal()

    def lag1(block):
        s = x[block_indices(len(x), 252, 400, block_length=block, seed=1)]
        return np.corrcoef(s[:, :-1].ravel(), s[:, 1:].ravel())[0, 1]

    assert lag1(21) == pytest.approx(0.6 * 20 / 21, abs=0.03)
    assert abs(lag1(1)) < 0.02


# --- rendements joints -------------------------------------------------------
def test_correlation_is_kept():
    r = make_returns(1500)
    idx = block_indices(len(r), 252, 400, block_length=21, seed=2)
    simulated = r.to_numpy()[idx].reshape(-1, 3)
    assert np.corrcoef(simulated.T) == pytest.approx(r.corr().to_numpy(), abs=0.02)


def test_recentering_keeps_the_covariance():
    r = make_returns()
    c = recenter_returns(r)
    assert c.mean().to_numpy() == pytest.approx(np.zeros(3), abs=1e-15)
    pd.testing.assert_frame_equal(c.cov(), r.cov())


# --- portefeuille ------------------------------------------------------------
def test_by_hand_on_a_constant_history():
    """Un seul jour possible (+10 %, −20 %) : toutes les trajectoires sont identiques."""
    r = pd.DataFrame([[0.10, -0.20]] * 4, columns=["A", "B"],
                     index=pd.bdate_range("2020-01-01", periods=4))
    res = simulate_portfolio(r, pd.Series({"A": 0.5, "B": 0.5}), horizon=3, holding_period=2,
                             block_length=2, n_paths=200, cost_bps=100, recenter=False)
    # Fenêtre 1 : V = 0,95 puis 0,5·1,21 + 0,5·0,64 = 0,925 ; achat initial : 1 % le premier jour.
    v1 = 0.95 - 0.01
    v2 = v1 * 0.925 / 0.95
    # Fenêtre 2 : retour à 50/50 depuis (0,605 ; 0,32) / 0,925.
    turnover = abs(0.5 - 0.605 / 0.925) + abs(0.5 - 0.32 / 0.925)
    v3 = v2 * (0.95 - turnover * 0.01)
    assert res.nav[0] == pytest.approx([1.0, v1, v2, v3], abs=1e-14)
    assert res.turnover[0] == pytest.approx([1.0, turnover], abs=1e-14)
    assert res.max_drawdown[0] == pytest.approx(1 - v3)  # baisse dès le premier jour comptée
    assert res.summary().loc["VaR 5 %", "valeur"] == pytest.approx(1 - v3)
    assert res.summary().loc["CVaR 5 %", "valeur"] == pytest.approx(1 - v3)
    assert res.summary()["erreur de simulation"].abs().max() < 1e-12


@pytest.mark.parametrize("weights", [(0.5, 0.3, 0.2), (0.4, 0.2, 0.0), (1.2, -0.5, 0.3)])
def test_same_path_through_the_engine(weights):
    """Critère 1 : le moteur walk-forward redonne chaque trajectoire simulée."""
    r = make_returns()
    w = pd.Series(weights, index=r.columns)
    res = simulate_portfolio(r, w, horizon=60, holding_period=13, block_length=8, n_paths=200,
                             cost_bps=25, recenter=False)
    for path in (0, 57, 199):
        drawn = r.iloc[res.indices[path]].to_numpy()
        panel = pd.DataFrame(np.vstack([np.zeros((1, 3)), drawn]), columns=r.columns,
                             index=pd.bdate_range("2000-01-03", periods=61))
        history, _ = run_windows(iter_windows(panel, 1, 13, min_test_len=1),
                                 lambda train, prev: (w, 0), cost_rate=25 / 1e4)
        assert res.nav[path, 1:] == pytest.approx(history["strategy_nav"].to_numpy(), abs=1e-12)
        traded = history.loc[history["rebalance"] == 1, "turnover"].to_numpy()
        assert res.turnover[path] == pytest.approx(traded, abs=1e-12)


def test_weights_are_matched_by_name():
    r = make_returns()
    w = pd.Series({"A": 0.7, "B": 0.2, "C": 0.1})
    a = simulate_portfolio(r, w, horizon=30, n_paths=200)
    b = simulate_portfolio(r, w[["C", "A", "B"]], horizon=30, n_paths=200)
    assert np.array_equal(a.nav, b.nav)


def test_seed_reproducibility():
    r = make_returns()
    a, b, c = (simulate_portfolio(r, equal(r), horizon=40, n_paths=200, seed=s) for s in (1, 1, 2))
    assert np.array_equal(a.nav, b.nav)
    assert not np.array_equal(a.nav, c.nav)


def test_chunks_do_not_change_the_result(monkeypatch):
    import portfolio_lab.simulation as sim

    r = make_returns()
    a = simulate_portfolio(r, equal(r), horizon=40, n_paths=250)
    monkeypatch.setattr(sim, "_CHUNK", 60)
    b = simulate_portfolio(r, equal(r), horizon=40, n_paths=250)
    assert np.array_equal(a.nav, b.nav)


def test_default_removes_the_past_mean():
    r = make_returns(1000) + 0.002
    centered = simulate_portfolio(r, equal(r), n_paths=2000, cost_bps=0)
    raw = simulate_portfolio(r, equal(r), n_paths=2000, cost_bps=0, recenter=False)
    assert centered.recentered and not raw.recentered
    assert centered.terminal_wealth.mean() == pytest.approx(1.0, abs=0.02)
    assert raw.terminal_wealth.mean() > 1.5


def test_max_drawdown_by_hand_is_peak_to_trough():
    r = pd.DataFrame({"A": [0.25, -0.40, 0.10]}, index=pd.bdate_range("2020-01-01", periods=3))
    res = simulate_portfolio(r, pd.Series({"A": 1.0}), horizon=3, holding_period=3,
                             block_length=3, n_paths=300, cost_bps=0, recenter=False)
    by_start = {0: 0.40, 1: 0.40, 2: 0.40}  # 1,25→0,75 ; 1→0,6 (jamais regagné) ; 1,375→0,825
    for path in range(20):
        assert res.max_drawdown[path] == pytest.approx(by_start[res.indices[path, 0]])


# --- erreur de simulation ----------------------------------------------------
def test_simulation_error_matches_the_spread_over_seeds():
    r = make_returns(1000)
    # Blocs courts devant l'horizon : avec un seul bloc par trajectoire, il n'y aurait que 1 000
    # issues distinctes, trop peu pour une erreur-type de quantile.
    runs = [simulate_portfolio(r, equal(r), horizon=60, block_length=5, n_paths=1000,
                               seed=s).summary()
            for s in range(120)]
    values = pd.concat([x["valeur"] for x in runs], axis=1)
    announced = pd.concat([x["erreur de simulation"] for x in runs], axis=1).mean(axis=1)
    ratio = announced / values.std(axis=1, ddof=1)
    assert ratio.between(0.75, 1.3).all(), ratio


def test_too_few_paths_for_the_tail():
    r = make_returns()
    with pytest.raises(ValueError, match="trajectoires"):
        simulate_portfolio(r, equal(r), n_paths=100, alpha=0.05)


# --- données et poids refusés ------------------------------------------------
def test_missing_returns_are_named_not_filled():
    r = make_returns()
    r.iloc[10:13, 1] = np.nan
    with pytest.raises(ValueError, match=r"B \(3\)"):
        simulate_portfolio(r, equal(r))


@pytest.mark.parametrize("weights, message", [
    (pd.Series({"A": 0.5, "Z": 0.5}), "Z"),
    (pd.Series({"A": 0.5, "B": np.nan}), "poids"),
    (pd.Series([0.5, 0.5], index=["A", "A"]), "double"),
    (pd.Series(dtype=float), "poids")])
def test_bad_weights(weights, message):
    with pytest.raises(ValueError, match=message):
        simulate_portfolio(make_returns(), weights)


def test_ruin_is_an_error():
    r = pd.DataFrame({"A": [0.5] * 5}, index=pd.bdate_range("2020-01-01", periods=5))
    with pytest.raises(ValueError, match="valeur du portefeuille"):
        simulate_portfolio(r, pd.Series({"A": -2.0}), horizon=5, block_length=1, n_paths=200,
                           recenter=False)


@pytest.mark.parametrize("kwargs", [{"holding_period": 0}, {"cost_bps": -1}, {"alpha": 0.0},
                                    {"alpha": 1.0}])
def test_bad_settings(kwargs):
    r = make_returns()
    with pytest.raises(ValueError):
        simulate_portfolio(r, equal(r), **kwargs)


# --- défauts trouvés par la relecture du 2026-12-25 --------------------------
def test_dates_must_be_sorted_and_unique():
    r = make_returns()
    for bad in (r.iloc[::-1], pd.concat([r.iloc[:1], r])):
        with pytest.raises(ValueError, match="dates"):
            simulate_portfolio(bad, equal(r))


def test_duplicated_assets_are_refused():
    r = make_returns()
    with pytest.raises(ValueError, match="double"):
        simulate_portfolio(pd.concat([r, r[["A"]]], axis=1), equal(r))


def test_loss_beyond_100_percent_is_refused():
    r = make_returns()
    r.iloc[5, 1] = -1.8
    with pytest.raises(ValueError, match="−100 %.*B"):
        simulate_portfolio(r, equal(r), recenter=False)
    r.iloc[5, 1] = -0.9999
    r["B"] += 0.01
    r.iloc[5, 1] = -0.9999
    with pytest.raises(ValueError, match="recenter=False"):
        simulate_portfolio(r, equal(r))
    assert simulate_portfolio(r, equal(r), recenter=False).nav.min() > 0


def test_summary_reads_the_right_tail_and_alpha():
    r = make_returns(1000)
    res = simulate_portfolio(r, equal(r), alpha=0.10, block_length=63)
    s, w, d = res.summary()["valeur"], res.terminal_wealth, res.max_drawdown
    assert res.params["block_length"] == 63
    assert (np.diff(res.indices[:, :63], axis=1) % 1000 == 1).all()
    assert s["Richesse finale, quantile 10 %"] == pytest.approx(np.quantile(w, 0.10))
    assert s["VaR 10 %"] == pytest.approx(1 - np.quantile(w, 0.10))
    assert s["CVaR 10 %"] == pytest.approx(1 - w[w <= np.quantile(w, 0.10)].mean())
    assert s["Perte maximale, 10 % pires cas"] == pytest.approx(np.quantile(d, 0.90))
