from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd

from .walk_forward import iter_windows, run_windows

try:
	import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
	plt = None


@dataclass
class WalkForwardBacktestConfig:
	estimation_window: int = 252
	holding_period: int = 21
	transaction_cost_bps: float = 10.0
	long_only: bool = True
	frequency: str = "daily"
	fallback: str = "equal_weight"
	# Sharpe (stratégie ET benchmark). None = non fixé : 0.0 en appel direct,
	# taux de l'`ExperimentConfig` via `run_walk_forward`.
	risk_free_annual: Optional[float] = None


@dataclass
class WalkForwardBacktestResult:
	label: str
	history: pd.DataFrame
	weights_history: pd.DataFrame
	metrics: pd.Series


def _normalize_weights(weights: np.ndarray | pd.Series, index: pd.Index, long_only: bool) -> pd.Series:
	w = pd.Series(np.asarray(weights, dtype=float).flatten(), index=index)
	w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
	if long_only:
		w = w.clip(lower=0.0)
	total = float(w.sum())
	if total <= 0:
		return pd.Series(1.0 / len(index), index=index)
	return w / total


def _max_drawdown(nav: pd.Series) -> float:
	running_max = nav.cummax()
	drawdown = nav / running_max - 1.0
	return float(drawdown.min())


def _cagr(nav: pd.Series, periods_per_year: int) -> float:
	if nav.empty:
		return np.nan
	return float(nav.iloc[-1] ** (periods_per_year / len(nav)) - 1.0)


def performance_summary(history: pd.DataFrame, periods_per_year: int,
                        rf_annual: float = 0.0) -> pd.Series:
	strategy_returns = history["strategy_return"].dropna()
	benchmark_returns = history["benchmark_return"].dropna()
	nav = history["strategy_nav"].dropna()
	benchmark_nav = history["benchmark_nav"].dropna()

	if len(strategy_returns) == 0:
		raise ValueError("Backtest empty: no valid out-of-sample periods.")

	total_return = float(nav.iloc[-1] - 1.0)
	benchmark_total_return = float(benchmark_nav.iloc[-1] - 1.0)
	annualized_return = _cagr(nav, periods_per_year)
	annualized_vol = float(strategy_returns.std(ddof=1) * np.sqrt(periods_per_year))
	# Sharpe = (rendement annualisé EXCÉDENTAIRE) / volatilité. On soustrait bien rf.
	sharpe = (annualized_return - rf_annual) / annualized_vol if annualized_vol > 0 else np.nan
	benchmark_annualized_return = _cagr(benchmark_nav, periods_per_year)
	benchmark_annualized_vol = float(benchmark_returns.std(ddof=1) * np.sqrt(periods_per_year))
	benchmark_sharpe = ((benchmark_annualized_return - rf_annual) / benchmark_annualized_vol
	                    if benchmark_annualized_vol > 0 else np.nan)
	active_return = strategy_returns - benchmark_returns.reindex(strategy_returns.index).fillna(0.0)
	tracking_error = float(active_return.std(ddof=1) * np.sqrt(periods_per_year)) if len(active_return) > 1 else np.nan

	# « Average turnover » = par rebalancement (somme / nombre de fenêtres, turnover nul
	# compris), même définition que `markowitz` ; « daily » = moyenne par ligne d'historique.
	n_rebalances = int(history["rebalance"].sum())
	per_rebalance = n_rebalances or np.nan  # tranche sans rebalancement : moyenne non définie
	turnover = history["turnover"].fillna(0.0)
	bench = (history["benchmark_turnover"].fillna(0.0)
	         if "benchmark_turnover" in history.columns else None)
	bench_turnover = float(bench.sum()) / per_rebalance if bench is not None else 0.0
	bench_daily = float(bench.mean()) if bench is not None else 0.0
	fallback_count = (int(history["fallback"].sum())
	                  if "fallback" in history.columns else 0)

	return pd.Series(
		{
			"Total return (%)": total_return * 100,
			"CAGR (%)": annualized_return * 100,
			"Vol annualized (%)": annualized_vol * 100,
			"Sharpe": sharpe,
			"Max drawdown (%)": _max_drawdown(nav) * 100,
			"Benchmark total return (%)": benchmark_total_return * 100,
			"Benchmark CAGR (%)": benchmark_annualized_return * 100,
			"Benchmark vol annualized (%)": benchmark_annualized_vol * 100,
			"Benchmark Sharpe": benchmark_sharpe,
			"Tracking error (%)": tracking_error * 100 if pd.notna(tracking_error) else np.nan,
			"Average turnover": float(turnover.sum()) / per_rebalance,
			"Average benchmark turnover": bench_turnover,
			"Average daily turnover": float(turnover.mean()),
			"Average daily benchmark turnover": bench_daily,
			"Rebalance count": n_rebalances,
			"Fallback count": fallback_count,
		}
	)


def _default_compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
	# how="all" (et non "any") : on préserve les NaN PAR COLONNE pour que la sélection
	# d'actifs disponibles puisse se faire par fenêtre (cf. boucle walk-forward).
	return prices.pct_change().dropna(how="all")


def _periods_per_year(frequency: str) -> int:
	mapping = {"daily": 252, "weekly": 52, "monthly": 12, "yearly": 1}
	if frequency not in mapping:
		raise ValueError(f"Unknown frequency: {frequency!r}")
	return mapping[frequency]


def walk_forward_backtest(
	prices: pd.DataFrame,
	optimize_weights_fn: Callable[[pd.DataFrame], np.ndarray | pd.Series],
	*,
	backtest_config: Optional[WalkForwardBacktestConfig] = None,
	compute_returns_fn: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None,
	benchmark_weights_fn: Optional[Callable[[pd.DataFrame], np.ndarray | pd.Series]] = None,
	label: Optional[str] = None,
) -> WalkForwardBacktestResult:
	"""Backtest walk-forward hors échantillon (façade de `walk_forward.run_windows`).

	Entre deux rebalancements les quantités sont fixes : les poids dérivent, la rotation se
	compte contre les poids dérivés, et le repli « previous » les garde sans rien échanger.
	`weights_history` garde les poids cibles ; voir `run_windows`.
	"""
	bt_cfg = backtest_config or WalkForwardBacktestConfig()
	returns_fn = compute_returns_fn or _default_compute_returns

	# NB look-ahead : on NE supprime PAS globalement les colonnes ayant un NaN sur toute
	# la période (cela utiliserait la connaissance du futur sur quels actifs « survivent »).
	# On garde toutes les colonnes ; la sélection des actifs disponibles se fait PAR FENÊTRE
	# dans la boucle. Biais de survivance RÉSIDUEL : la composition de l'univers reste celle
	# d'aujourd'hui (cf. data.get_sp500_constituents) — correction point-in-time hors périmètre.
	px = prices.sort_index().ffill()
	returns = returns_fn(px)
	if returns.empty:
		raise ValueError("No returns computed from the provided prices.")

	window = bt_cfg.estimation_window
	step = bt_cfg.holding_period
	if len(returns) <= window + step:
		raise ValueError("Not enough observations for backtest. Reduce window or extend history.")

	cost_rate = (bt_cfg.transaction_cost_bps or 0.0) / 1e4

	def strategy_weights(train_returns: pd.DataFrame, prev_weights: pd.Series):
		cols = train_returns.columns
		fallback_used = 0
		try:
			weights = optimize_weights_fn(train_returns)
			weights = _normalize_weights(weights, cols, bt_cfg.long_only)
		except Exception as exc:
			fallback_used = 1
			if bt_cfg.fallback == "previous" and prev_weights.abs().sum() > 0:
				weights = _normalize_weights(prev_weights, prev_weights.index, bt_cfg.long_only)
			else:
				print(f"[WARN] fallback equal-weight for {label or 'strategy'}: {exc}")
				weights = pd.Series(1.0 / len(cols), index=cols)
		weights = _normalize_weights(weights.reindex(cols).fillna(0.0), cols, bt_cfg.long_only)
		return weights, fallback_used

	def benchmark_weights(train_returns: pd.DataFrame) -> pd.Series:
		cols = train_returns.columns
		if benchmark_weights_fn is None:
			return pd.Series(1.0 / len(cols), index=cols)
		weights = _normalize_weights(benchmark_weights_fn(train_returns), cols, True)
		return _normalize_weights(weights.reindex(cols).fillna(0.0), cols, True)

	# Coûts SYMÉTRIQUES : le benchmark 1/N rebalance aussi, il paie donc ses coûts.
	out = run_windows(iter_windows(returns, window, step, min_test_len=1), strategy_weights,
	                  cost_rate=cost_rate, benchmark_fn=benchmark_weights)
	if out is None:
		raise ValueError("Backtest empty: no usable out-of-sample windows.")
	history, weights_df = out
	history = history[["strategy_return", "benchmark_return", "turnover", "benchmark_turnover",
	                   "rebalance", "fallback", "missing_test", "strategy_nav", "benchmark_nav"]]
	metrics = performance_summary(history, _periods_per_year(bt_cfg.frequency),
	                              rf_annual=0.0 if bt_cfg.risk_free_annual is None
	                              else bt_cfg.risk_free_annual)
	return WalkForwardBacktestResult(
		label=label or "strategy",
		history=history,
		weights_history=weights_df,
		metrics=metrics,
	)


def plot_backtest_nav(results: dict[str, WalkForwardBacktestResult], ax=None):
	if plt is None:
		raise ImportError("matplotlib is required for plotting")
	if ax is None:
		_, ax = plt.subplots(figsize=(12, 6))
	first_result = next(iter(results.values()))
	first_result.history["benchmark_nav"].plot(ax=ax, lw=2, color="black", ls="--", label="Benchmark equal-weight")
	for name, result in results.items():
		result.history["strategy_nav"].plot(ax=ax, lw=2, label=name)
	ax.set_title("Walk-forward out-of-sample backtest")
	ax.set_ylabel("Cumulative value (base 1)")
	ax.legend()
	return ax


__all__ = [
	"WalkForwardBacktestConfig",
	"WalkForwardBacktestResult",
	"performance_summary",
	"walk_forward_backtest",
	"plot_backtest_nav",
]
