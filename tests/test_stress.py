"""B-045 : rejeu de crises et chocs hypothétiques (`portfolio_lab/stress.py`)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from portfolio_lab.stress import (HISTORICAL_CRISES, MissingPricesError, PeriodNotCoveredError,
                                  period_returns, replay, replay_crises, shock_table,
                                  stress_covariance)

DATES = pd.bdate_range("2020-01-06", periods=6)
PRICES = pd.DataFrame({"A": [100, 110, 121, 121, 60.5, 60.5],
                       "B": [50, 50, 25, 25, 25, 50.0]}, index=DATES)
HALF = pd.Series({"A": 0.5, "B": 0.5})


# --- extraction de la période ------------------------------------------------
def test_period_starts_from_the_close_of_the_first_date():
    r = period_returns(PRICES, DATES[1], DATES[3])
    assert list(r.index) == list(DATES[2:4])
    assert r.loc[DATES[2]].tolist() == pytest.approx([0.10, -0.50])


def test_start_on_a_weekend_uses_the_previous_close():
    friday, monday = DATES[4], DATES[5]
    r = period_returns(PRICES, friday + pd.Timedelta(days=1), monday)
    assert list(r.index) == [monday] and r["B"].iloc[0] == pytest.approx(1.0)


@pytest.mark.parametrize("start, end", [
    ("2019-12-30", DATES[3]), (DATES[1], "2020-02-01"), ("2008-09-12", "2009-03-09")])
def test_period_outside_the_data(start, end):
    with pytest.raises(PeriodNotCoveredError, match="2020-01-06"):
        period_returns(PRICES, start, end)


def test_reversed_or_empty_period():
    with pytest.raises(ValueError, match="période"):
        period_returns(PRICES, DATES[3], DATES[3])


def test_asset_without_any_price_is_named():
    p = PRICES.assign(C=np.nan)
    with pytest.raises(MissingPricesError, match=r"aucun prix.*: C") as e:
        period_returns(p, DATES[1], DATES[3])
    assert e.value.unquoted == ["C"] and e.value.holes == {}


def test_hole_is_named_and_never_filled():
    p = PRICES.copy()
    p.loc[DATES[2], "B"] = np.nan
    with pytest.raises(MissingPricesError, match=r"troués.*: B \(1\)") as e:
        period_returns(p, DATES[1], DATES[4])
    assert e.value.holes == {"B": 1} and e.value.unquoted == []


def test_missing_reference_close_is_a_hole():
    p = PRICES.copy()
    p.loc[DATES[1], "B"] = np.nan  # pas de cours la veille du premier jour
    with pytest.raises(MissingPricesError, match="B"):
        period_returns(p, DATES[1], DATES[3])


def test_hole_outside_the_period_does_not_matter():
    p = PRICES.copy()
    p.loc[DATES[0], "B"] = np.nan
    assert len(period_returns(p, DATES[1], DATES[3])) == 2


def test_returns_input_is_not_differenced_again():
    r = PRICES.pct_change(fill_method=None).iloc[1:]
    got = period_returns(r, DATES[1], DATES[3], kind="returns")
    pd.testing.assert_frame_equal(got, r.loc[DATES[2]:DATES[3]])


# --- rejeu -------------------------------------------------------------------
def test_replay_by_hand():
    out = replay(PRICES, HALF, DATES[0], DATES[4], holding_period=2, cost_bps=100)
    # Fenêtre 1 : 1,05 (−1 % de frais) puis 0,5·1,21 + 0,5·0,5 = 0,855.
    v1 = 1.05 - 0.01
    v2 = v1 * 0.855 / 1.05
    turnover = abs(0.5 - 0.605 / 0.855) + abs(0.5 - 0.25 / 0.855)
    v3 = v2 * (1 - turnover * 0.01)  # jour sans mouvement, frais du retour aux cibles
    v4 = v3 * 0.75
    assert out.nav.tolist() == pytest.approx([1.0, v1, v2, v3, v4])
    assert out.nav.index[0] == DATES[0]
    assert out.total_return == pytest.approx(v4 - 1)
    assert out.max_drawdown == pytest.approx(1 - v4 / v1)
    assert out.turnover == pytest.approx(1 + turnover)
    assert out.excluded == [] and out.excluded_weight == 0.0


def test_drawdown_counts_the_first_day():
    p = pd.DataFrame({"A": [100, 80, 90.0]}, index=DATES[:3])
    out = replay(p, pd.Series({"A": 1.0}), DATES[0], DATES[2], cost_bps=0)
    assert out.max_drawdown == pytest.approx(0.20)


def test_drop_is_explicit_and_reported():
    p = PRICES.assign(C=np.nan)
    w = pd.Series({"A": 0.3, "B": 0.3, "C": 0.2})  # 20 % de trésorerie
    with pytest.raises(MissingPricesError):
        replay(p, w, DATES[0], DATES[4])
    out = replay(p, w, DATES[0], DATES[4], missing="drop")
    assert out.excluded == ["C"] and out.excluded_weight == pytest.approx(0.2)
    # Le poids exclu est réparti au prorata ; la trésorerie ne change pas.
    same = replay(PRICES, pd.Series({"A": 0.4, "B": 0.4}), DATES[0], DATES[4])
    assert out.nav.tolist() == pytest.approx(same.nav.tolist())


def test_drop_everything_is_an_error():
    with pytest.raises(MissingPricesError):
        replay(PRICES * np.nan, HALF, DATES[0], DATES[4], missing="drop")


def test_unknown_missing_policy():
    with pytest.raises(ValueError, match="missing"):
        replay(PRICES, HALF, DATES[0], DATES[4], missing="ffill")


def test_asset_not_in_the_prices_is_an_error():
    with pytest.raises(ValueError, match="Z"):
        replay(PRICES, pd.Series({"A": 0.5, "Z": 0.5}), DATES[0], DATES[4])


def test_crises_table_shows_what_cannot_be_replayed():
    crises = {"Dedans": (str(DATES[0].date()), str(DATES[4].date())),
              "2008": HISTORICAL_CRISES["Crise financière 2008"]}
    table = replay_crises(PRICES, HALF, crises)
    assert list(table.index) == ["Dedans", "2008"]
    assert table.loc["Dedans", "Statut"] == "rejouée"
    assert "hors des données" in table.loc["2008", "Statut"]
    assert np.isnan(table.loc["2008", "Rendement (%)"])


def test_crises_table_reports_missing_assets():
    crises = {"Dedans": (str(DATES[0].date()), str(DATES[4].date()))}
    p, w = PRICES.assign(C=np.nan), pd.Series({"A": 0.4, "B": 0.4, "C": 0.2})
    refused = replay_crises(p, w, crises)
    assert "C" in refused.loc["Dedans", "Statut"]
    assert np.isnan(refused.loc["Dedans", "Rendement (%)"])
    kept = replay_crises(p, w, crises, missing="drop")
    assert kept.loc["Dedans", "Titres exclus"] == "C"
    assert kept.loc["Dedans", "Poids exclu (%)"] == pytest.approx(20)


# --- chocs sur la covariance -------------------------------------------------
def make_cov(n: int = 6, t: int = 40, seed: int = 0) -> pd.DataFrame:
    x = np.random.default_rng(seed).normal(0, 0.01, (t, n)) * np.arange(1, n + 1)
    return pd.DataFrame(x, columns=list("ABCDEFGH")[:n]).cov()


def corr(cov) -> np.ndarray:
    c = np.asarray(cov)
    s = np.sqrt(np.diag(c))
    return c / np.outer(s, s)


def test_no_shock_changes_nothing():
    cov = make_cov()
    pd.testing.assert_frame_equal(stress_covariance(cov), cov)


@pytest.mark.parametrize("t", [40, 4])  # t = 4 : covariance de rang 3 pour 6 actifs
@pytest.mark.parametrize("lam", [0.0, 0.3, 0.9, 1.0])
def test_shocked_matrix_is_valid(t, lam):
    cov = make_cov(t=t)
    out = stress_covariance(cov, vol_multiplier=2.0, corr_to_one=lam)
    assert np.array_equal(out.to_numpy(), out.to_numpy().T)
    assert np.linalg.eigvalsh(out).min() >= -1e-12 * np.trace(out)
    assert np.sqrt(np.diag(out)) == pytest.approx(2 * np.sqrt(np.diag(cov)), rel=1e-12)
    assert corr(out) == pytest.approx((1 - lam) * corr(cov) + lam, abs=1e-12)


def test_two_assets_by_hand():
    cov = np.array([[0.04, 0.0], [0.0, 0.01]])
    out = stress_covariance(cov, vol_multiplier=2, corr_to_one=0.5)
    assert out == pytest.approx(np.array([[0.16, 0.04], [0.04, 0.04]]))


def test_volatility_multiplier_per_asset():
    out = stress_covariance(make_cov(2), vol_multiplier=pd.Series({"B": 3.0, "A": 1.0}))
    assert np.sqrt(np.diag(out) / np.diag(make_cov(2))) == pytest.approx([1, 3])


@pytest.mark.parametrize("cov, kwargs, message", [
    ([[1, 2], [2, 1]], {}, "semi-définie"), ([[1, 0.5], [0.2, 1]], {}, "symétrique"),
    ([[0, 0], [0, 1]], {}, "variance"), ([[1, np.nan], [np.nan, 1]], {}, "manquante"),
    ([[1, 0], [0, 1]], {"corr_to_one": 1.2}, "corr_to_one"),
    ([[1, 0], [0, 1]], {"corr_to_one": -0.1}, "corr_to_one"),
    ([[1, 0], [0, 1]], {"vol_multiplier": 0}, "vol_multiplier")])
def test_refused_covariances_and_shocks(cov, kwargs, message):
    with pytest.raises(ValueError, match=message):
        stress_covariance(np.array(cov, dtype=float), **kwargs)


def test_shock_table_by_hand():
    cov = pd.DataFrame([[1e-4, 0], [0, 1e-4]], index=["A", "B"], columns=["A", "B"])
    table = shock_table(cov, HALF, {"Référence": (1, 0), "Tout": (2, 1)}, horizon=4)
    base = np.sqrt(0.5) * 0.01 * 2  # quatre périodes : √4
    assert table.loc["Référence", "Volatilité (%)"] == pytest.approx(100 * base)
    assert table.loc["Référence", "VaR (%)"] == pytest.approx(100 * base * norm.ppf(0.95))
    assert table.loc["Référence", "CVaR (%)"] == pytest.approx(
        100 * base * norm.pdf(norm.ppf(0.95)) / 0.05)
    assert table.loc["Tout", "Volatilité (%)"] == pytest.approx(100 * 2 * 0.01 * 2)
    assert table.loc["Tout", "Multiple de la référence"] == pytest.approx(2 * np.sqrt(2))


def test_shock_table_matches_weights_by_name():
    cov = make_cov(2)
    w = pd.Series({"A": 0.9, "B": 0.1})
    pd.testing.assert_frame_equal(shock_table(cov, w), shock_table(cov, w[["B", "A"]]))
    with pytest.raises(ValueError, match="Z"):
        shock_table(cov, pd.Series({"A": 0.5, "Z": 0.5}))


# --- défauts trouvés par la relecture du 2026-12-25 --------------------------
def test_drop_refuses_short_positions():
    """Répartir le poids exclu au prorata inverserait le sens du portefeuille."""
    p = PRICES.assign(C=np.nan)
    for w in ({"A": 0.5, "C": -0.8}, {"A": 0.5, "B": -0.3, "C": 0.2}):
        with pytest.raises(ValueError, match="découvert"):
            replay(p, pd.Series(w), DATES[0], DATES[4], missing="drop")


LONG = pd.DataFrame({"A": np.linspace(100, 80, 40), "B": np.linspace(50, 60, 40)},
                    index=pd.bdate_range("2020-02-03", periods=40))


@pytest.mark.parametrize("kind", ["prices", "returns"])
def test_missing_sessions_are_an_error(kind):
    data = LONG if kind == "prices" else LONG.pct_change(fill_method=None).iloc[1:]
    cut = data.drop(data.loc["2020-02-17":"2020-02-28"].index)
    with pytest.raises(MissingPricesError, match="2020-02-14.*2020-03-02"):
        replay(cut, HALF, "2020-02-05", "2020-03-20", kind=kind)
    assert len(replay(cut, HALF, "2020-02-05", "2020-03-20", kind=kind, max_gap_days=30).nav) > 2


def test_last_close_too_far_from_the_requested_end():
    p = LONG.drop(LONG.loc["2020-03-02":"2020-03-20"].index)
    with pytest.raises(MissingPricesError, match="séances"):
        replay(p, HALF, "2020-02-05", "2020-03-18")


def test_monthly_prices_are_refused():
    monthly = pd.DataFrame({"A": [1, 2, 3, 4.0], "B": 1.0},
                           index=pd.date_range("2020-01-31", periods=4, freq="ME"))
    with pytest.raises(MissingPricesError, match="séances"):
        replay(monthly, HALF, "2020-02-19", "2020-03-23")


def test_table_shows_the_closes_actually_used():
    table = replay_crises(LONG, HALF, {"X": ("2020-02-09", "2020-03-08")})  # deux dimanches
    assert table.loc["X", ["Début", "Fin"]].tolist() == ["2020-02-07", "2020-03-06"]


@pytest.mark.parametrize("index", [
    LONG.index + pd.Timedelta(hours=16), LONG.index.tz_localize("UTC"),
    LONG.index.strftime("%Y-%m-%d"), LONG.index[::-1],
    LONG.index[:1].append(LONG.index[:-1])])
def test_ambiguous_dates_are_refused(index):
    with pytest.raises(ValueError, match="dates"):
        replay(LONG.set_axis(index), HALF, "2020-02-05", "2020-03-20")


@pytest.mark.parametrize("value", [0.0, -1.0, np.inf])
def test_unusable_price_is_named_and_can_be_dropped(value):
    p = PRICES.astype(float).copy()
    p.loc[DATES[2], "B"] = value
    with pytest.raises(MissingPricesError, match=r"B \(1\)"):
        replay(p, HALF, DATES[0], DATES[4])
    out = replay(p, HALF, DATES[0], DATES[4], missing="drop")
    alone = replay(PRICES, pd.Series({"A": 1.0}), DATES[0], DATES[4])
    assert out.excluded == ["B"] and out.nav.tolist() == pytest.approx(alone.nav.tolist())


def test_duplicated_columns_are_refused():
    twice = pd.concat([PRICES, PRICES[["A"]]], axis=1)
    with pytest.raises(ValueError, match="double"):
        replay(twice, HALF, DATES[0], DATES[4])
    with pytest.raises(ValueError, match="double"):
        period_returns(twice, DATES[0], DATES[4])
    with pytest.raises(ValueError, match="double"):
        shock_table(twice.cov(), HALF)


def test_asset_with_zero_weight_is_not_held():
    p = PRICES.assign(C=np.nan)
    out = replay(p, pd.Series({"A": 0.5, "B": 0.5, "C": 0.0}), DATES[0], DATES[4])
    assert out.nav.tolist() == replay(PRICES, HALF, DATES[0], DATES[4]).nav.tolist()


def test_prices_and_returns_give_the_same_replay():
    r = LONG.pct_change(fill_method=None).iloc[1:]
    a = replay(LONG, HALF, "2020-02-05", "2020-03-20")
    b = replay(r, HALF, "2020-02-05", "2020-03-20", kind="returns")
    assert a.nav.index.equals(b.nav.index) and b.nav.index[0] == pd.Timestamp("2020-02-05")
    assert a.nav.tolist() == pytest.approx(b.nav.tolist(), abs=1e-14)


def test_missing_returns_are_named():
    r = PRICES.pct_change(fill_method=None).iloc[1:]
    r.loc[DATES[3], "B"] = np.nan
    with pytest.raises(MissingPricesError, match=r"B \(1\)"):
        replay(r, HALF, DATES[1], DATES[4], kind="returns")
    r["B"] = np.nan
    with pytest.raises(MissingPricesError, match="aucun.*: B"):
        replay(r, HALF, DATES[1], DATES[4], kind="returns")


def test_crises_table_values():
    crises = {"X": (str(DATES[0].date()), str(DATES[4].date()))}
    row = replay_crises(PRICES, HALF, crises, holding_period=9, cost_bps=0).loc["X"]
    # V : 1 ; 1,05 ; 0,855 ; 0,855 ; 0,5·0,605 + 0,25 = 0,5525
    assert row["Séances"] == 4
    assert row["Rendement (%)"] == pytest.approx(-44.75)
    assert row["Perte maximale (%)"] == pytest.approx(100 * (1 - 0.5525 / 1.05))
    assert row["Pire jour (%)"] == pytest.approx(100 * (0.5525 / 0.855 - 1))


def test_published_crisis_dates_and_shocks():
    assert HISTORICAL_CRISES == {
        "Crise financière 2008": ("2008-09-12", "2009-03-09"),
        "COVID-19 2020": ("2020-02-19", "2020-03-23"),
        "Resserrement 2022": ("2022-01-03", "2022-10-12")}
    table = shock_table(make_cov(2), HALF)
    assert table.loc["Référence", "Multiple de la référence"] == pytest.approx(1)
    assert table.loc["Volatilités × 2", "Multiple de la référence"] == pytest.approx(2)
    cov = make_cov(2)
    full = 0.5 * np.sqrt(np.diag(cov)).sum()
    assert table.loc["Corrélations à 1", "Volatilité (%)"] == pytest.approx(100 * full)


def test_correlation_shock_can_reduce_a_long_short_risk():
    cov = pd.DataFrame(np.diag([1e-4, 1e-4]), index=["A", "B"], columns=["A", "B"])
    table = shock_table(cov, pd.Series({"A": 1.0, "B": -1.0}), {"Tout à 1": (1, 1)})
    assert table.loc["Tout à 1", "Volatilité (%)"] == pytest.approx(0, abs=1e-6)
