"""B-045 : calculs de la page « Crises » (`outil/crises.py`), sur un snapshot synthétique."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import portfolio_lab as pl
from outil import crises


@pytest.fixture()
def root(tmp_path) -> str:
    rng = np.random.default_rng(0)
    index = pd.bdate_range("2017-01-02", "2022-12-30")
    names = [f"T{i:02d}" for i in range(12)] + ["AMCR", "TROU"]
    r = rng.normal(0.0003, 0.008, (len(index), 1)) + rng.normal(0, 0.01, (len(index), 14))
    prices = pd.DataFrame(100 * np.cumprod(1 + r, axis=0), index=index, columns=names)
    prices.iloc[700, -1] = np.nan
    pl.save_snapshot(prices, crises.STRESS_SNAPSHOT, tmp_path, source="synthétique")
    yield str(tmp_path)
    crises.stress_inputs.cache_clear()


def test_inputs_are_out_of_sample_and_exclusions_are_listed(root):
    inputs = crises.stress_inputs(root)
    assert inputs.excluded == ["AMCR", "TROU"]
    assert len(inputs.returns) == len(inputs.prices) - 1 - crises.STRESS_ESTIMATION
    for w in inputs.weights.values():
        assert w.sum() == pytest.approx(1) and w.min() >= 0
        assert w.max() <= crises.STRESS_W_MAX + 1e-9


def test_weights_ignore_what_comes_after(root, tmp_path):
    """Changer le futur ne change pas les poids."""
    raw = pl.load_snapshot(crises.STRESS_SNAPSHOT, root)
    raw.iloc[crises.STRESS_ESTIMATION + 1:] *= np.linspace(1, 3, len(raw.columns))
    other = tmp_path / "autre"
    pl.save_snapshot(raw, crises.STRESS_SNAPSHOT, other, source="synthétique")
    a, b = crises.stress_inputs(root), crises.stress_inputs(str(other))
    for name in crises.STRESS_PORTFOLIOS:
        pd.testing.assert_series_equal(a.weights[name], b.weights[name])


def test_services_pass_every_setting_to_the_package(root):
    inputs = crises.stress_inputs(root)
    for name, block, recenter in (("1/N", 5, True), ("CVaR minimale", 21, False)):
        got = crises.stress_simulation(name, 63, block, recenter, root, n_paths=400)
        want = pl.simulate_portfolio(inputs.returns, inputs.weights[name], horizon=63,
                                     block_length=block, recenter=recenter, n_paths=400)
        assert got["losses"] == pytest.approx(100 * (1 - want.terminal_wealth))
        pd.testing.assert_frame_equal(got["summary"], 100 * want.summary())
        pd.testing.assert_frame_equal(crises.stress_replays(name, root),
                                      pl.replay_crises(inputs.prices, inputs.weights[name]))
        shock = crises.stress_shock(name, 3.0, 0.4, root)
        table = pl.shock_table(inputs.returns.cov(), inputs.weights[name],
                               {"Sans choc": (1, 0), "Avec choc": (3, 0.4)}, horizon=21)
        pd.testing.assert_frame_equal(shock, table)


def test_missing_snapshot_is_an_error_not_an_empty_result(tmp_path):
    with pytest.raises(FileNotFoundError):
        crises.stress_inputs(str(tmp_path))
