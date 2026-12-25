"""`portfolio_lab/optimizers.py` (test_pipeline.py §3 et §8d)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import portfolio_lab as pl

RF = 0.04
OBJECTIVES = ["min_variance", "max_sharpe", "max_return", "max_utility"]
LONG_ONLY_OPTIMIZERS = {
    "cvxpy": lambda: pl.CVXPYOptimizer(),
    "slsqp": lambda: pl.ScipyOptimizer(),
    "diff_evol": lambda: pl.DifferentialEvolutionOptimizer(maxiter=60),
}
BASELINES = {
    "equal_weight": lambda: pl.EqualWeightOptimizer(),
    "inverse_vol": lambda: pl.InverseVolatilityOptimizer(),
    "risk_parity": lambda: pl.RiskParityOptimizer(),
    "max_divers": lambda: pl.MaxDiversificationOptimizer(),
    "hrp": lambda: pl.HRPOptimizer(),
}


def _solve(opt, mu, sigma, objective, long_only):
    w = opt.solve(
        mu, sigma, objective=objective, rf=RF, long_only=long_only, w_max=1.0,
        risk_aversion=3.0, mu_target=None,
    )
    return np.asarray(w).flatten()


@pytest.mark.parametrize("objective", OBJECTIVES)
@pytest.mark.parametrize("oname", list(LONG_ONLY_OPTIMIZERS))
def test_long_only_optimizers(oname, objective, mu_sigma) -> None:
    """§3 : somme = 1 et long-only pour cvxpy / slsqp / diff_evol × 4 objectifs."""
    mu, sigma = mu_sigma
    w = _solve(LONG_ONLY_OPTIMIZERS[oname](), mu, sigma, objective, long_only=True)
    assert abs(w.sum() - 1) < 1e-4
    assert w.min() > -1e-6
    assert np.isfinite(pl.portfolio_stats(w, mu, sigma, RF)).all()


def test_lagrangian_budget(mu_sigma) -> None:
    """§3 : le lagrangien analytique (ventes à découvert permises) somme à 1.

    `max_sharpe` est couvert par le cas à 4 actifs de B-022 : le tangent n'existe pas sur
    `mu_sigma` à rf = 0.04.
    """
    mu, sigma = mu_sigma
    w = _solve(pl.AnalyticLagrangian(), mu, sigma, "min_variance", long_only=False)
    assert abs(w.sum() - 1) < 1e-4


@pytest.mark.parametrize("case", ["negative_denominator", "zero_denominator"])
def test_lagrangian_max_sharpe_raises_without_tangent(case, mu_sigma) -> None:
    """1ᵀΣ⁻¹(μ−rf) <= 0 : diviser donnerait le Sharpe MINIMAL (< 0) ou un NaN."""
    mu, sigma = mu_sigma
    if case == "zero_denominator":
        mu = np.full(len(mu), RF)
    else:
        assert np.ones(len(mu)) @ np.linalg.solve(sigma, mu - RF) < 0  # le cas teste bien
    with pytest.raises(ValueError, match="pas de portefeuille tangent"):
        _solve(pl.AnalyticLagrangian(), mu, sigma, "max_sharpe", long_only=False)


@pytest.mark.parametrize("objective", ["max_return", "max_utility"])
def test_lagrangian_rejects_unsupported_objectives(objective, mu_sigma) -> None:
    """§3 : le script attrape et affiche l'erreur ; ici on fige ce comportement (ValueError)."""
    mu, sigma = mu_sigma
    with pytest.raises(ValueError, match="Lagrangien ne gère pas"):
        _solve(pl.AnalyticLagrangian(), mu, sigma, objective, long_only=False)


@pytest.mark.parametrize("oname", list(BASELINES))
def test_risk_baselines(oname, mu_sigma) -> None:
    """§3 (baselines basées risque) : somme = 1, poids ≥ 0."""
    mu, sigma = mu_sigma
    w = np.asarray(BASELINES[oname]().solve(mu, sigma, rf=RF, long_only=True, w_max=1.0)).flatten()
    assert abs(w.sum() - 1) < 1e-4
    assert w.min() > -1e-6
    assert np.isfinite(pl.portfolio_stats(w, mu, sigma, RF)).all()


@pytest.mark.parametrize("oname", list(BASELINES))
def test_risk_baselines_respect_w_max(oname, mu_sigma) -> None:
    """§8d : w_max respecté par les baselines (cas qui force le plafonnement)."""
    mu, sigma = mu_sigma
    w_max = 0.05
    w = np.asarray(BASELINES[oname]().solve(mu, sigma, long_only=True, w_max=w_max)).flatten()
    assert w.max() <= w_max + 1e-6
    assert abs(w.sum() - 1) < 1e-4


# --------------------------------------------------------------------------- #
#  B-038 : invariance de CVXPYOptimizer.solve() à l'échelle de μ, Σ           #
# --------------------------------------------------------------------------- #
# μ, Σ, rf et mu_target multipliés par le même k : l'argmin ne change pas pour ces
# objectifs, seule la précision du solveur pourrait en dépendre. k = 1/252 correspond
# aux entrées PAR PÉRIODE (journalières), k = 1/252² à une échelle encore plus petite.
SCALES = [1 / 252**2, 1 / 252, 1.0, 252.0]
SCALE_OBJECTIVES = ["max_sharpe", "min_variance", "max_utility", "target_return"]
SCALE_L1_TOL = 1e-6


def _cvxpy_scaled(mu, sigma, k, objective, w_max):
    mu_target = k * float(np.mean(mu))  # rendement de 1/N : faisable pour tout w_max ≥ 1/N
    w = pl.CVXPYOptimizer().solve(
        k * mu, k * sigma, objective=objective, rf=k * RF, long_only=True, w_max=w_max,
        risk_aversion=3.0, mu_target=mu_target,
    )
    return np.asarray(w).flatten()


@pytest.mark.parametrize("w_max", [1.0, 0.15])
@pytest.mark.parametrize("k", SCALES, ids=["k=1/252^2", "k=1/252", "k=1", "k=252"])
@pytest.mark.parametrize("objective", SCALE_OBJECTIVES)
def test_cvxpy_weights_invariant_to_scale(objective, k, w_max, mu_sigma) -> None:
    """B-038 : mêmes poids (écart L1 < 1e-6) que μ, Σ soient annualisés ou multipliés par k."""
    mu, sigma = mu_sigma
    w_ref = _cvxpy_scaled(mu, sigma, 1.0, objective, w_max)
    w_k = _cvxpy_scaled(mu, sigma, k, objective, w_max)
    assert abs(w_k.sum() - 1) < 1e-6
    assert w_k.min() > -1e-6
    assert w_k.max() <= w_max + 1e-6
    assert np.abs(w_k - w_ref).sum() < SCALE_L1_TOL


def test_cvxpy_max_sharpe_infeasible_at_any_scale(mu_sigma) -> None:
    """B-038 : la mise à l'échelle interne garde l'erreur explicite quand tous les μ < rf."""
    _, sigma = mu_sigma
    mu = np.full(sigma.shape[0], RF - 0.01)
    for k in (1 / 252, 1.0):
        with pytest.raises(ValueError, match="max_sharpe infaisable"):
            pl.CVXPYOptimizer().solve(k * mu, k * sigma, objective="max_sharpe", rf=k * RF)


# --------------------------------------------------------------------------- #
#  B-022 : max_sharpe avec ventes à découvert, poids dans [−w_max, w_max]     #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("w_max", [0.3, 1.0])
def test_cvxpy_max_sharpe_short_is_bounded(w_max, mu_sigma) -> None:
    """B-022 : budget = 1, |w| ≤ w_max (y compris w_max = 1) et ventes à découvert actives."""
    mu, sigma = mu_sigma
    w = pl.CVXPYOptimizer().solve(mu, sigma, objective="max_sharpe", rf=RF,
                                  long_only=False, w_max=w_max)
    assert abs(w.sum() - 1) < 1e-8
    assert np.abs(w).max() <= w_max + 1e-8
    assert w.min() < -1e-3


def test_cvxpy_max_sharpe_short_matches_lagrangian_when_bounds_inactive() -> None:
    """B-022 : bornes inactives => le portefeuille tangent analytique (L1 < 1e-6)."""
    mu = np.array([0.14, 0.11, 0.09, 0.06])
    vol = np.array([0.20, 0.25, 0.18, 0.15])
    sigma = np.outer(vol, vol) * (0.7 * np.eye(4) + 0.3)
    w_ref = pl.AnalyticLagrangian().solve(mu, sigma, objective="max_sharpe", rf=RF)
    assert w_ref.min() < 0 and np.abs(w_ref).max() < 1  # le cas teste bien le short, sans borne
    assert abs(w_ref.sum() - 1) < 1e-12
    w = pl.CVXPYOptimizer().solve(mu, sigma, objective="max_sharpe", rf=RF,
                                  long_only=False, w_max=1.0)
    assert np.abs(w - w_ref).sum() < 1e-6


# --------------------------------------------------------------------------- #
#  B-024 : un échec de SLSQP est une erreur explicite, jamais des poids        #
# --------------------------------------------------------------------------- #
SLSQP_OPTIMIZERS = {
    "slsqp": pl.ScipyOptimizer,
    "max_diversification": pl.MaxDiversificationOptimizer,
}


def _force_slsqp_failure(monkeypatch) -> None:
    """Le vrai `minimize`, limité à 1 itération : `success=False`."""
    real = pl.optimizers.minimize

    def one_iteration(*args, **kwargs):
        kwargs["options"] = {**kwargs["options"], "maxiter": 1}
        return real(*args, **kwargs)

    monkeypatch.setattr(pl.optimizers, "minimize", one_iteration)


@pytest.mark.parametrize("name", list(SLSQP_OPTIMIZERS))
def test_slsqp_raises_when_not_converged(name, mu_sigma, monkeypatch) -> None:
    mu, sigma = mu_sigma
    _force_slsqp_failure(monkeypatch)
    with pytest.raises(RuntimeError, match=f"{name} : SLSQP n'a pas convergé"):
        SLSQP_OPTIMIZERS[name]().solve(mu, sigma)


@pytest.mark.parametrize("name", list(SLSQP_OPTIMIZERS))
def test_slsqp_failure_is_counted_as_fallback(name, prices, experiment_cfg, bt_cfg,
                                              monkeypatch) -> None:
    """Dans le walk-forward, chaque échec apparaît dans « Fallback count » (invariant 2)."""
    cfg = replace(experiment_cfg, optimizer=SLSQP_OPTIMIZERS[name]())
    ok = pl.run_walk_forward(prices, cfg, backtest_config=bt_cfg)
    assert ok.metrics["Fallback count"] == 0
    _force_slsqp_failure(monkeypatch)
    ko = pl.run_walk_forward(prices, cfg, backtest_config=bt_cfg)
    assert ko.metrics["Fallback count"] == ko.metrics["Rebalance count"] > 0


@pytest.mark.parametrize("name", list(SLSQP_OPTIMIZERS))
def test_slsqp_returns_solver_point_when_converged(name, mu_sigma, monkeypatch) -> None:
    """B-024 : convergence normale => exactement les poids de SLSQP, sans retouche."""
    mu, sigma = mu_sigma
    real, results = pl.optimizers.minimize, []

    def spy(*args, **kwargs):
        results.append(real(*args, **kwargs))
        return results[-1]

    monkeypatch.setattr(pl.optimizers, "minimize", spy)
    w = SLSQP_OPTIMIZERS[name]().solve(mu, sigma)
    assert results[-1].success
    np.testing.assert_array_equal(w, results[-1].x)


# --------------------------------------------------------------------------- #
#  B-054 : parité de risque exacte (forme convexe, sans SLSQP)                 #
# --------------------------------------------------------------------------- #
def _risk_spread(w, sigma) -> float:
    """(max − min) / moyenne des contributions w_i (Σw)_i : 0 si la parité est parfaite."""
    c = w * (sigma @ w)
    return float((c.max() - c.min()) / c.mean())


@pytest.mark.parametrize("scale", [1.0, 1 / 252, 1e4], ids=["annuel", "quotidien", "grand"])
def test_risk_parity_equalises_contributions_at_any_scale(mu_sigma, scale) -> None:
    mu, sigma = mu_sigma
    w = pl.RiskParityOptimizer().solve(mu, sigma * scale)
    assert abs(w.sum() - 1) < 1e-12 and w.min() > 0
    assert _risk_spread(w, sigma) < 1e-6


def test_risk_parity_equalises_contributions_on_every_window(prices) -> None:
    """Volatilités très inégales : le cas où SLSQP s'arrêtait avant l'optimum."""
    rets = pl.compute_returns(prices, "simple") * np.geomspace(0.3, 4.0, prices.shape[1])
    for start in range(252, len(rets), 126):
        sigma = pl.LedoitWolfCovariance().estimate(rets.iloc[start - 252:start]).to_numpy() * 252
        w = pl.RiskParityOptimizer().solve(None, sigma)
        assert _risk_spread(w, sigma) < 1e-6


def test_risk_parity_closed_forms() -> None:
    """Corrélation constante : poids ∝ 1/σ ; deux actifs : idem, quelle que soit la corrélation."""
    vol = np.array([0.10, 0.20, 0.25, 0.60])
    sigma = np.outer(vol, vol) * (0.6 * np.eye(4) + 0.4)
    np.testing.assert_allclose(pl.RiskParityOptimizer().solve(None, sigma),
                               (1 / vol) / (1 / vol).sum(), rtol=1e-8)
    pair = np.array([[0.04, -0.03], [-0.03, 0.09]])
    np.testing.assert_allclose(pl.RiskParityOptimizer().solve(None, pair), [0.6, 0.4], rtol=1e-8)


def test_risk_parity_respects_the_cap(mu_sigma) -> None:
    mu, sigma = mu_sigma
    free = pl.RiskParityOptimizer().solve(mu, sigma)
    cap = float(np.sort(free)[-3])                     # deux poids dépassent le plafond
    w = pl.RiskParityOptimizer().solve(mu, sigma, w_max=cap)
    assert abs(w.sum() - 1) < 1e-12 and w.max() <= cap + 1e-12
    np.testing.assert_array_equal(pl.RiskParityOptimizer().solve(mu, sigma, w_max=0.999), free)


@pytest.mark.parametrize("bad", ["variance nulle", "NaN", "plafond impossible"])
def test_risk_parity_failures_are_explicit(mu_sigma, bad) -> None:
    mu, sigma = mu_sigma
    sigma, w_max = sigma.copy(), 1.0
    if bad == "variance nulle":
        sigma[0, :] = sigma[:, 0] = 0.0
    elif bad == "NaN":
        sigma[0, 0] = np.nan
    else:
        w_max = 0.5 / len(sigma)
    with pytest.raises((ValueError, RuntimeError), match="risk_parity"):
        pl.RiskParityOptimizer().solve(mu, sigma, w_max=w_max)


def test_risk_parity_failure_is_counted_as_fallback(prices, experiment_cfg, bt_cfg,
                                                    monkeypatch) -> None:
    cfg = replace(experiment_cfg, optimizer=pl.RiskParityOptimizer())
    ok = pl.run_walk_forward(prices, cfg, backtest_config=bt_cfg)
    assert ok.metrics["Fallback count"] == 0
    monkeypatch.setattr(pl.RiskParityOptimizer, "max_iter", 1)
    ko = pl.run_walk_forward(prices, cfg, backtest_config=bt_cfg)
    assert ko.metrics["Fallback count"] == ko.metrics["Rebalance count"] > 0


# --------------------------------------------------------------------------- #
#  B-040 : Hierarchical Risk Parity (López de Prado 2016)                      #
# --------------------------------------------------------------------------- #
def _two_clusters():
    """A = (0, 1) : variances 0,04 et corrélation 0,5 ; B = (2, 3) : variances 0,01, corrélation 0,5."""
    s = np.zeros((4, 4))
    s[:2, :2] = [[0.04, 0.02], [0.02, 0.04]]
    s[2:, 2:] = [[0.01, 0.005], [0.005, 0.01]]
    return s


def test_hrp_between_clusters_follows_inverse_cluster_variance() -> None:
    # Variance d'une grappe à poids égaux : A = ¼(0,04 + 0,04 + 2·0,02) = 0,03 ; B = 0,0075.
    # Part de A = V_B / (V_A + V_B) = 0,0075 / 0,0375 = 0,2 (inverse des variances : 1 pour 4).
    w = pl.HRPOptimizer().solve(np.zeros(4), _two_clusters())
    assert w[:2].sum() == pytest.approx(0.2, abs=1e-12)
    assert w[2:].sum() == pytest.approx(0.8, abs=1e-12)
    assert w == pytest.approx([0.1, 0.1, 0.4, 0.4], abs=1e-12)  # égaux dans une grappe


def test_hrp_quasi_diagonal_order_groups_correlated_assets() -> None:
    perm = [0, 2, 1, 3]  # grappes A = {0, 2} et B = {1, 3} : les actifs liés ne sont plus voisins
    s = _two_clusters()[np.ix_(perm, perm)]
    order = pl.hrp_order(s)
    assert sorted(order) == [0, 1, 2, 3]
    pos = {a: i for i, a in enumerate(order)}
    assert abs(pos[0] - pos[2]) == 1 and abs(pos[1] - pos[3]) == 1  # grappes {0, 2} et {1, 3}
    # la même allocation, quel que soit l'ordre des colonnes
    w = pl.HRPOptimizer().solve(np.zeros(4), s)
    assert w == pytest.approx(np.array([0.1, 0.4, 0.1, 0.4]), abs=1e-12)


def test_hrp_properties_on_random_psd_and_cap() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(size=(60, 8))
    s = np.cov(a, rowvar=False) * 252
    w = pl.HRPOptimizer().solve(np.zeros(8), s)
    assert (w >= 0).all() and w.sum() == pytest.approx(1.0)
    capped = pl.HRPOptimizer().solve(np.zeros(8), s, w_max=0.2)
    assert capped.max() <= 0.2 + 1e-9 and capped.sum() == pytest.approx(1.0)


def test_hrp_rejects_invalid_sigma() -> None:
    s = _two_clusters()
    s[0, 0] = 0.0
    with pytest.raises(ValueError, match="hrp"):
        pl.HRPOptimizer().solve(np.zeros(4), s)


def test_hrp_asymmetric_case_with_frozen_weights() -> None:
    # A = (0, 1) : variances 0,04 et 0,01, covariance 0,01 ; B = (2, 3) : 0,25 et 0,01, cov. 0,025.
    # Poids en inverse de variance : A (0,2 ; 0,8) -> V_A = 0,0112 ; B (1/26 ; 25/26) -> V_B = 7,75/676.
    # Part de A = V_B / (V_A + V_B) ; dans une grappe, poids en inverse de variance.
    s = np.zeros((4, 4))
    s[:2, :2] = [[0.04, 0.01], [0.01, 0.01]]
    s[2:, 2:] = [[0.25, 0.025], [0.025, 0.01]]
    v_a, v_b = 0.0112, 7.75 / 676
    a = v_b / (v_a + v_b)
    expected = np.array([0.2 * a, 0.8 * a, (1 - a) / 26, (1 - a) * 25 / 26])
    w = pl.HRPOptimizer().solve(np.zeros(4), s)
    assert w == pytest.approx(expected, abs=1e-12)
    perm = [0, 2, 1, 3]  # colonnes mélangées : même allocation, remise en ordre
    w_perm = pl.HRPOptimizer().solve(np.zeros(4), s[np.ix_(perm, perm)])
    assert w_perm == pytest.approx(expected[perm], abs=1e-12)


def test_hrp_cap_is_applied_after_the_fact_and_single_asset() -> None:
    w = pl.HRPOptimizer().solve(np.zeros(4), _two_clusters(), w_max=0.3)
    assert w == pytest.approx([0.2, 0.2, 0.3, 0.3], abs=1e-9)
    assert pl.HRPOptimizer().solve(np.zeros(1), np.array([[0.04]])) == pytest.approx(np.ones(1))


# --------------------------------------------------------------------------- #
#  B-041 : minimisation de la CVaR (Rockafellar-Uryasev 2000, programme linéaire) #
# --------------------------------------------------------------------------- #
def _scenarios(seed: int = 0, t: int = 200, n: int = 5):
    return np.random.default_rng(seed).normal(0.0005, 0.01, (t, n)) * np.linspace(0.8, 1.6, n)


def _empirical_cvar(losses: np.ndarray, alpha: float) -> float:
    """Moyenne des pertes au-delà de la VaR : avec T = 200 et α = 0,95, les 10 plus grandes."""
    k = int(round((1 - alpha) * len(losses)))
    return float(np.sort(losses)[-k:].mean())


def test_cvar_optimizer_budget_cap_and_value_equals_empirical_cvar() -> None:
    sc = _scenarios()
    opt = pl.CVaROptimizer(sc, alpha=0.95)
    w = opt.solve(np.zeros(5), np.eye(5), w_max=0.5)
    assert (w >= -1e-9).all() and w.sum() == pytest.approx(1.0, abs=1e-9)
    assert w.max() <= 0.5 + 1e-9
    emp = _empirical_cvar(-(sc @ w), 0.95)
    assert opt.last_cvar == pytest.approx(emp, abs=1e-8)
    # aucun portefeuille tiré au hasard ne fait mieux (optimalité, w_max respecté)
    rng = np.random.default_rng(1)
    for _ in range(200):
        r = np.clip(rng.dirichlet(np.ones(5)), 0, 0.5)
        r = r / r.sum()
        if r.max() <= 0.5 + 1e-12:
            assert _empirical_cvar(-(sc @ r), 0.95) >= emp - 1e-9


def test_cvar_optimizer_prefers_the_asset_without_tail_losses() -> None:
    rng = np.random.default_rng(2)
    t = 200
    a = np.full(t, 0.01)
    a[rng.choice(t, 12, replace=False)] = -0.10  # perte de queue, moyenne proche de celle de B
    b = rng.normal(0.0, 0.02, t)
    w = pl.CVaROptimizer(np.column_stack([a, b])).solve(np.zeros(2), np.eye(2))
    assert w[1] > w[0] and w[1] > 0.6


def test_cvar_optimizer_validation() -> None:
    sc = _scenarios()
    with pytest.raises(ValueError, match="plafond"):
        pl.CVaROptimizer(sc).solve(np.zeros(5), np.eye(5), w_max=0.1)
    with pytest.raises(ValueError, match="alpha"):
        pl.CVaROptimizer(sc, alpha=1.0)
    with pytest.raises(ValueError, match="colonnes"):
        pl.CVaROptimizer(sc).solve(np.zeros(4), np.eye(4))
    with pytest.raises(ValueError, match="colonnes"):
        pl.CVaROptimizer(sc).solve(np.zeros(5), np.eye(4))
