"""`estimation.ml.features.build_ml_dataset` : prix, rendements et volumes alignés par DATES (B-039, M1).

La fonction découpe ses fenêtres par position. Si `returns` ne commence pas à la deuxième date de
`prices`, les features sont calculées sur les jours à prédire : une fuite.
"""
from __future__ import annotations

import importlib
import re
import warnings

import numpy as np
import pandas as pd
import pytest

import portfolio_lab as pl
from portfolio_lab.estimation.ml import features as ml

T, HORIZON, LATE_ROW = 330, 21, 25
OPTIONS = dict(horizon=HORIZON, normalize="global_zscore")


@pytest.fixture(scope="module")
def clean() -> pd.DataFrame:
    """Douze titres de volatilités différentes, T0 introduit à la 26e séance."""
    rng = np.random.default_rng(3)
    steps = rng.normal(0, 1, (T, 12)) * np.linspace(0.005, 0.02, 12)
    raw = pd.DataFrame(100 * np.exp(steps.cumsum(axis=0)), columns=[f"T{i}" for i in range(12)],
                       index=pd.bdate_range("2019-01-01", periods=T))
    raw.iloc[:LATE_ROW, 0] = np.nan
    return pl.clean_prices(raw)


def test_returns_cut_at_the_last_introduction_are_refused(clean) -> None:
    returns = pl.compute_returns(clean, "simple")       # drop="any" : commence avec T0
    assert returns.index[0] == clean.index[LATE_ROW + 1]
    with pytest.raises(ValueError, match='drop="all"'):
        ml.build_ml_dataset(clean, returns, **OPTIONS)


@pytest.mark.parametrize("shift", ["rendements non coupés", "fin manquante", "date changée"])
def test_any_other_date_mismatch_is_refused(clean, shift) -> None:
    returns = pl.compute_returns(clean, "simple", drop="all")
    if shift == "rendements non coupés":
        returns = clean.pct_change(fill_method=None)
    elif shift == "fin manquante":
        returns = returns.iloc[:-1]
    else:                                               # même longueur, une date différente
        dates = returns.index.to_list()
        dates[100] += pd.Timedelta(hours=1)
        returns = returns.set_axis(pd.DatetimeIndex(dates))
    with pytest.raises(ValueError, match="alignés"):
        ml.build_ml_dataset(clean, returns, **OPTIONS)


def test_volume_must_have_the_dates_of_prices(clean) -> None:
    returns = pl.compute_returns(clean, "simple", drop="all")
    volume = pd.DataFrame(1e6, index=clean.index, columns=clean.columns)
    with pytest.raises(ValueError, match="volume"):
        ml.build_ml_dataset(clean, returns, volume=volume.iloc[LATE_ROW:], **OPTIONS)


def test_features_do_not_change_when_the_predicted_days_change(clean) -> None:
    """Avec l'usage documenté : le label bouge, aucune feature de la première date ne bouge."""
    start = ml.MIN_ESTIMATION_WINDOW                    # ligne de prix où part le premier label
    changed = clean.copy()
    changed.iloc[start + 1:] *= np.random.default_rng(9).uniform(0.5, 2.0, (T - start - 1, 12))

    def first_date(prices):
        X, y = ml.build_ml_dataset(prices, pl.compute_returns(prices, "simple", drop="all"),
                                   **OPTIONS)
        date = X.index[0][0]
        return X.loc[date], y.loc[date]

    (X_ref, y_ref), (X_got, y_got) = first_date(clean), first_date(changed)
    want = clean.iloc[start + HORIZON] / clean.iloc[start] - 1
    np.testing.assert_allclose(y_ref, want[y_ref.index])
    assert (y_ref - y_got).abs().min() > 1e-6
    pd.testing.assert_frame_equal(X_got, X_ref)


def test_documented_usage_keeps_late_titles() -> None:
    """La docstring ne doit plus conseiller l'appel qui tronque les rendements."""
    for call in re.findall(r"compute_returns\(prices.*?\)", ml.compute_features.__doc__):
        assert 'drop="all"' in call
    assert "compute_returns(prices" in ml.compute_features.__doc__


# --- B-031 : fonctions publiques et fuite de données ----------------------------------------------

W = 300                     # >= 275 : en dessous, mom_12m vaut toujours 0 et une fuite y serait invisible
FEATURES = ["mom_1m", "mom_3m", "mom_6m", "mom_12m", "vol_21d", "vol_63d", "vol_diff",
            "ma_dist_50", "ma_dist_200", "dist_52w_high", "rsi_14", "rolling_dd"]
SECTORS = pd.Series(["A", "B", "C"] * 4, index=[f"T{i}" for i in range(12)])


def _market(seed: int = 5, rows: int = 380):
    rng = np.random.default_rng(seed)
    steps = rng.normal(0, 1, (rows, 12)) * np.linspace(0.005, 0.02, 12)
    index = pd.bdate_range("2019-01-01", periods=rows)
    columns = [f"T{i}" for i in range(12)]
    prices = pd.DataFrame(100 * np.exp(steps.cumsum(axis=0)), index=index, columns=columns)
    volume = pd.DataFrame(rng.uniform(1e5, 1e6, (rows, 12)), index=index, columns=columns)
    return prices, volume


def _returns(prices: pd.DataFrame) -> pd.DataFrame:
    return pl.compute_returns(prices, "simple", drop="all")


@pytest.fixture(scope="module")
def market():
    return _market()


@pytest.mark.parametrize("normalize", ["sector_zscore", "global_zscore", "rank"])
def test_no_feature_uses_prices_or_volumes_after_date(market, normalize) -> None:
    """Changer les lignes >= k ne change aucune variable datée jusqu'à prices.index[k].

    La ligne datée prices.index[t] est calculée avec les prix jusqu'à t - 1 : modifier à
    partir de k = t (le jour t lui-même compris) ne doit donc rien changer jusqu'à t = k.
    """
    prices, volume = market
    k = 340
    changed, changed_volume = prices.copy(), volume.copy()
    rng = np.random.default_rng(9)
    changed.iloc[k:] *= rng.uniform(0.5, 2.0, (len(prices) - k, 12))
    changed_volume.iloc[k:] *= rng.uniform(0.1, 10.0, (len(prices) - k, 12))
    options = dict(sector_map=SECTORS, estimation_window=W, horizon=HORIZON, normalize=normalize)

    X_ref, y_ref = ml.build_ml_dataset(prices, _returns(prices), volume=volume, **options)
    X_got, y_got = ml.build_ml_dataset(changed, _returns(changed), volume=changed_volume, **options)

    assert (X_ref[FEATURES + ["rel_volume"]].abs().max() > 0).all()  # aucune inactive
    dates = X_ref.index.get_level_values("date")
    past = dates <= prices.index[k]
    assert dates[past].nunique() == k - W + 1
    pd.testing.assert_frame_equal(X_got[past], X_ref[past])
    assert not np.allclose(X_got[~past], X_ref[~past])      # la perturbation est bien visible
    assert not np.allclose(y_got, y_ref)


def test_compute_features_ignores_the_last_row(market) -> None:
    prices, volume = (frame.iloc[:W] for frame in market)
    changed, changed_volume = prices.copy(), volume.copy()
    changed.iloc[-1] *= np.random.default_rng(2).uniform(0.5, 2.0, 12)
    changed_volume.iloc[-1] *= 50
    want = ml.compute_features(prices, _returns(prices), SECTORS, volume)
    got = ml.compute_features(changed, _returns(changed), SECTORS, changed_volume)
    assert list(want.columns)[:12] == FEATURES and list(want.index) == list(prices.columns)
    pd.testing.assert_frame_equal(got, want)


def test_volume_primitive_ignores_the_last_row(market) -> None:
    """La primitive seule, sans la normalisation qui suit."""
    volume = market[1]
    changed = volume.copy()
    changed.iloc[-1] *= 50
    pd.testing.assert_series_equal(ml._relative_volume(None, volume=changed),
                                   ml._relative_volume(None, volume=volume))


@pytest.mark.parametrize("mode", ["simple", "zscore"])
def test_targets_are_the_forward_returns(market, mode) -> None:
    """Les cibles regardent le futur par construction : prix[t + h] / prix[t] - 1."""
    prices = market[0]
    X, y = ml.build_ml_dataset(prices, _returns(prices), estimation_window=W, horizon=HORIZON,
                               normalize="global_zscore", target_mode=mode)
    assert y.index.equals(X.index) and y.name == f"fwd_ret_{HORIZON}d"
    for row in (W, len(prices) - HORIZON - 1):              # première et dernière décision
        want = prices.iloc[row + HORIZON] / prices.iloc[row] - 1
        if mode == "zscore":
            want = ml.cross_section_zscore(want)
        np.testing.assert_allclose(y.loc[prices.index[row]], want)
    dates = y.index.get_level_values("date").unique()
    assert dates.equals(prices.index[W:len(prices) - HORIZON].rename("date"))


def test_too_short_history_is_refused(market) -> None:
    prices = market[0].iloc[:200]
    with pytest.raises(ValueError, match="Pas assez"):
        ml.build_ml_dataset(prices, _returns(prices))


def test_cross_section_zscore() -> None:
    series = pd.Series([1.0, 2.0, 3.0], index=list("abc"))
    np.testing.assert_allclose(ml.cross_section_zscore(series), [-1, 0, 1])
    assert (ml.cross_section_zscore(series * 0 + 4) == 0).all()
    outlier = pd.Series([0.0] * 50 + [1.0])
    assert ml.cross_section_zscore(outlier).max() == 3.0    # écrêté à 3


def test_sector_zscore_is_computed_inside_each_sector() -> None:
    series = pd.Series([1.0, 2.0, 3.0, 10.0, 20.0, 30.0], index=list("abcdef"))
    sectors = pd.Series(["X"] * 3 + ["Y"] * 3, index=list("abcdef"))
    np.testing.assert_allclose(ml.sector_zscore(series, sectors), [-1, 0, 1, -1, 0, 1])


def test_rank_normalize() -> None:
    got = ml.rank_normalize(pd.Series([30.0, 10.0, np.nan, 20.0]))
    np.testing.assert_allclose(got, [1.0, 0.0, np.nan, 0.5])
    assert (ml.rank_normalize(pd.Series([7.0])) == 0.5).all()


def test_check_no_leakage_passes_and_detects_a_leak(market, monkeypatch) -> None:
    prices = market[0].iloc[:100]
    assert ml.check_no_leakage(prices, _returns(prices))
    monkeypatch.setattr(ml, "compute_features",
                        lambda px, ret, sector_map=None: px.tail(1).T)   # lit le prix du jour t
    with pytest.raises(AssertionError, match="LEAKAGE"):
        ml.check_no_leakage(prices, _returns(prices))


def test_check_zscore_properties() -> None:
    centred = pd.DataFrame({"f": np.linspace(-1.6, 1.6, 12)})
    assert ml.check_zscore_properties(centred)
    assert not ml.check_zscore_properties(centred + 2)
    assert not ml.check_zscore_properties(centred * 3)


def test_feature_ic_analysis(market) -> None:
    prices = market[0]
    table = ml.feature_ic_analysis(prices, _returns(prices), estimation_window=W, horizon=HORIZON)
    assert set(table.index) <= set(FEATURES) and "mom_12m" in table.index
    assert list(table.columns) == ["IC_mean", "IC_std", "ICIR", "t_stat", "n_periods"]
    assert table["IC_mean"].abs().is_monotonic_decreasing
    assert (table["IC_mean"].abs() <= 100).all()            # en %
    assert (table["n_periods"] == len(prices) - HORIZON - W).all()


# --- B-057 : erreurs de calcul --------------------------------------------------------------------

VOLUME_FEATURES = ["rel_volume"]


def test_volume_features_appear_when_volume_is_given(market) -> None:
    prices, volume = (frame.iloc[:W] for frame in market)
    got = ml.compute_features(prices, _returns(prices), volume=volume, normalize="global_zscore")
    assert list(got.columns) == FEATURES + VOLUME_FEATURES
    past = volume.shift(1)
    want = ml.cross_section_zscore(past.iloc[-1] / past.iloc[-21:].mean())
    np.testing.assert_allclose(got["rel_volume"], want)


def test_volume_unknown_for_every_title_is_not_turned_into_zeros(market) -> None:
    prices, volume = (frame.iloc[:W] for frame in market)
    for unknown in (volume * np.nan, volume.iloc[-10:]):          # aucune valeur, trop court
        with pytest.warns(UserWarning, match="rel_volume"):
            got = ml.compute_features(prices, _returns(prices), volume=unknown)
        assert list(got.columns) == FEATURES + VOLUME_FEATURES
        assert got[VOLUME_FEATURES].isna().all().all()


@pytest.mark.parametrize("gap", ["début", "fin"])
def test_dataset_with_volume_missing_on_some_windows(market, gap) -> None:
    prices, volume = market[0], market[1].copy()
    volume.iloc[slice(None, W + 10) if gap == "début" else slice(-60, None)] = np.nan
    with pytest.warns(UserWarning, match="rel_volume"):
        X, _ = ml.build_ml_dataset(prices, _returns(prices), volume=volume, estimation_window=W,
                                   horizon=HORIZON, normalize="global_zscore")
    assert list(X.columns) == FEATURES + VOLUME_FEATURES
    missing = X["rel_volume"].isna().groupby(level="date").all()
    assert missing.any() and not missing.all()


def test_an_error_on_one_date_is_not_swallowed(market, monkeypatch) -> None:
    prices, original, calls = market[0], ml.compute_features, []

    def fails_on_third_date(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("calcul impossible")
        return original(*args, **kwargs)

    monkeypatch.setattr(ml, "compute_features", fails_on_third_date)
    with pytest.raises(RuntimeError, match="calcul impossible"):
        ml.build_ml_dataset(prices, _returns(prices), estimation_window=W, horizon=HORIZON)


def test_default_window_is_long_enough_for_mom_12m(market) -> None:
    prices = market[0]
    X, _ = ml.build_ml_dataset(prices, _returns(prices), horizon=HORIZON, normalize="global_zscore")
    assert (X["mom_12m"].groupby(level="date").std() > 0).all()


@pytest.mark.parametrize("normalize", ["sector_zscore", "global_zscore", "rank"])
def test_a_feature_without_enough_history_stays_nan_and_is_reported(market, normalize) -> None:
    prices = market[0].iloc[:253]
    with pytest.warns(UserWarning, match="mom_12m"):
        got = ml.compute_features(prices, _returns(prices), SECTORS, normalize=normalize)
    assert got["mom_12m"].isna().all()
    assert got.drop(columns="mom_12m").notna().all().all()


def test_row_date_matches_features_and_documented_target(market) -> None:
    """Ligne datée t : variables arrêtées à t - 1, cible prix[t + h] / prix[t] - 1."""
    prices = market[0]
    X, y = ml.build_ml_dataset(prices, _returns(prices), estimation_window=W, horizon=HORIZON,
                               normalize="global_zscore")
    row = W + 7
    date = prices.index[row]
    window = prices.iloc[row - W:row + 1]
    want = ml.compute_features(window, _returns(window), normalize="global_zscore")
    pd.testing.assert_frame_equal(X.loc[date], want, check_names=False)
    np.testing.assert_allclose(y.loc[date], prices.iloc[row + HORIZON] / prices.iloc[row] - 1)


def test_sector_zscore_falls_back_to_the_global_zscore() -> None:
    """Secteur d'un seul titre, titre sans secteur, secteur vide : z-score sur tout l'univers."""
    series = pd.Series([1.0, 2.0, 3.0, 10.0, 20.0, 5.0], index=list("abcdef"))
    sectors = pd.Series(["X", "X", "X", "Y", np.nan], index=list("abcdf"))      # e : absent
    got = ml.sector_zscore(series, sectors)
    globale = ml.cross_section_zscore(series)
    np.testing.assert_allclose(got[list("abc")], [-1, 0, 1])
    np.testing.assert_allclose(got[list("def")], globale[list("def")])


@pytest.mark.parametrize("normalize, neutral", [("rank", 0.5), ("global_zscore", 0.0)])
def test_a_missing_value_is_filled_with_the_neutral_value(market, normalize, neutral) -> None:
    """Titre sans aucun prix dans la fenêtre : ni le pire ni le meilleur rang."""
    prices = market[0].iloc[:W].copy()
    prices["T3"] = np.nan
    got = ml.compute_features(prices, _returns(prices), normalize=normalize)
    assert (got.loc["T3"] == neutral).all()


@pytest.mark.parametrize("mode", ["simple", "zscore"])
def test_a_missing_target_drops_the_row(market, mode) -> None:
    prices = market[0].copy()
    row = W + 7
    prices.iloc[row + HORIZON, 3] = np.nan
    _, y = ml.build_ml_dataset(prices, _returns(prices), estimation_window=W, horizon=HORIZON,
                               normalize="global_zscore", target_mode=mode)
    got = y.loc[prices.index[row]]
    assert "T3" not in got.index and len(got) == 11
    if mode == "zscore":
        np.testing.assert_allclose(got.mean(), 0.0, atol=1e-12)


def test_rsi_without_losses_is_100() -> None:
    steps = np.arange(1.0, 41.0)
    prices = pd.DataFrame({"hausse": 100 + steps, "baisse": 100 - steps, "plate": 100.0 + 0 * steps})
    got = ml._rsi(prices)
    assert got["hausse"] == 100.0 and got["baisse"] == 0.0
    assert np.isnan(got["plate"])                 # ni hausse ni baisse : indéfini, puis neutre


@pytest.mark.parametrize("column", FEATURES + VOLUME_FEATURES)
def test_check_no_leakage_detects_a_leak_in_every_feature(market, monkeypatch, column) -> None:
    prices, volume = (frame.iloc[:W] for frame in market)
    real = ml.compute_features

    def leaky(px, ret, sector_map=None, volume=None):
        out = real(px, ret, sector_map=sector_map, volume=volume)
        today = volume.iloc[-1] / 1e6 if column in VOLUME_FEATURES else px.iloc[-1] / 100
        return out.assign(**{column: out[column] + today})

    monkeypatch.setattr(ml, "compute_features", leaky)
    with pytest.raises(AssertionError, match=f"LEAKAGE.*{column}"):
        ml.check_no_leakage(prices, _returns(prices), volume=volume)


def test_check_no_leakage_detects_a_value_that_disappears(market, monkeypatch) -> None:
    prices = market[0].iloc[:W]
    real = ml.compute_features

    def leaky(px, ret, sector_map=None):
        out = real(px, ret, sector_map=sector_map)
        return out.assign(mom_1m=out["mom_1m"].mask(px.iloc[-1] > 500))

    monkeypatch.setattr(ml, "compute_features", leaky)
    with pytest.raises(AssertionError, match="LEAKAGE.*mom_1m"):
        ml.check_no_leakage(prices, _returns(prices))


def test_check_no_leakage_names_what_it_could_not_test(market) -> None:
    prices = market[0].iloc[:100]
    with pytest.warns(UserWarning, match="non contrôlées.*mom_12m"):
        assert ml.check_no_leakage(prices, _returns(prices))


def test_check_no_leakage_accepts_a_late_title(clean) -> None:
    returns = pl.compute_returns(clean, "simple", drop="all")
    assert ml.check_no_leakage(clean, returns)


def test_import_does_not_silence_warnings() -> None:
    with warnings.catch_warnings():
        warnings.resetwarnings()
        importlib.reload(ml)
        assert not warnings.filters


@pytest.mark.parametrize("mode", ["simple", "log"])
def test_check_no_leakage_accepts_a_price_gap(market, mode) -> None:
    """Un prix manquant au milieu, comblé ou non par compute_returns : ce n'est pas une fuite."""
    prices = market[0].iloc[:W].copy()
    prices.iloc[-10, 3] = np.nan
    assert ml.check_no_leakage(prices, pl.compute_returns(prices, mode, drop="all"))
