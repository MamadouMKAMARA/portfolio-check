"""Fixtures partagées : les mêmes données synthétiques que `test_pipeline.py` (seed 7).

Toutes les fixtures sont de portée session et ne doivent pas être modifiées par les tests.
La suite est hors ligne par construction : `_no_network` (détail dans sa docstring) fait
échouer toute connexion réseau faite en Python ou par curl_cffi (backend HTTP de yfinance).
"""

from __future__ import annotations

import importlib
import importlib.util
import socket

import pandas as pd
import pytest

import portfolio_lab as pl
from portfolio_lab.backtest import WalkForwardBacktestConfig

RF = 0.04  # taux sans risque annuel utilisé partout dans test_pipeline.py


class NetworkAccessBlocked(BaseException):
    """Levée par la garde réseau.

    Hérite de ``BaseException`` (pas d'``Exception``) : un ``except Exception`` du code testé
    (ex. le repli Wikipédia de ``data.get_sp500_constituents``, ou les ``try`` internes de
    yfinance) ne peut pas l'avaler, donc le test échoue au lieu de passer en silence.
    """


def _blocked(what: str):
    def refuse(*args, **kwargs):
        raise NetworkAccessBlocked(f"accès réseau interdit pendant les tests : {what}")
    return refuse


@pytest.fixture(scope="session", autouse=True)
def _no_network():
    """Interdire le réseau pendant les tests.

    Bloqué (lève ``NetworkAccessBlocked``) :
    - ``socket.socket.connect`` et ``connect_ex`` vers une adresse IP, boucle locale comprise
      (un proxy HTTP local ferait sinon passer les requêtes) : requests, urllib, http.client,
      asyncio… ; les sockets Unix (adresse ``str``/``bytes``) restent permises ;
    - ``socket.getaddrinfo`` (résolution DNS) ;
    - curl_cffi, qui ouvre ses connexions en C (libcurl) hors de ``socket`` : ``Curl.perform``
      et ``AsyncCurl.add_handle`` ; yfinance ≥ 0.2.5x l'utilise par défaut ;
    - ``yfinance.download``, appelé avant ses threads (une erreur dans un thread de yfinance
      ne remonterait pas et ``download`` attendrait sans fin).
    Non bloqué : une autre extension C qui ouvrirait ses propres sockets (aucune dans
    requirements.txt à ce jour), ou un sous-processus (``curl``…).
    """
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def guarded(real):
        def method(sock, address):
            if isinstance(address, (str, bytes)):  # socket Unix : pas de réseau
                return real(sock, address)
            raise NetworkAccessBlocked(f"accès réseau interdit pendant les tests : {address!r}")
        return method

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(socket.socket, "connect", guarded(real_connect))
        mp.setattr(socket.socket, "connect_ex", guarded(real_connect_ex))
        mp.setattr(socket, "getaddrinfo", _blocked("getaddrinfo"))
        if importlib.util.find_spec("curl_cffi") is not None:
            curl = importlib.import_module("curl_cffi.curl")
            aio = importlib.import_module("curl_cffi.aio")
            mp.setattr(curl.Curl, "perform", _blocked("curl_cffi Curl.perform"))
            mp.setattr(aio.AsyncCurl, "add_handle", _blocked("curl_cffi AsyncCurl.add_handle"))
        if importlib.util.find_spec("yfinance") is not None:
            mp.setattr(importlib.import_module("yfinance"), "download", _blocked("yfinance.download"))
        yield


@pytest.fixture(scope="session")
def constituents() -> pd.DataFrame:
    """40 titres, 4 secteurs de 10 (test_pipeline.py l.26-27)."""
    sectors = ["Tech"] * 10 + ["Fin"] * 10 + ["Health"] * 10 + ["Energy"] * 10
    return pd.DataFrame({"sector": sectors}, index=[f"A{i:02d}" for i in range(40)])


@pytest.fixture(scope="session")
def prices(constituents) -> pd.DataFrame:
    return pl.make_synthetic_prices(constituents, start="2019-01-01", end="2025-12-31", seed=7)


@pytest.fixture(scope="session")
def rets(prices) -> pd.DataFrame:
    """Rendements simples des 252 derniers prix (sections 2, 3, 8d)."""
    return pl.compute_returns(prices.iloc[-252:], "simple")


@pytest.fixture(scope="session")
def rets_full(prices) -> pd.DataFrame:
    """Rendements simples sur tout l'historique (sections 9 à 11)."""
    return pl.compute_returns(prices, "simple")


@pytest.fixture(scope="session")
def mu_sigma(rets):
    """μ et Σ annualisés (×252) de la section 3."""
    return rets.mean().values * 252, rets.cov().values * 252


@pytest.fixture(scope="session")
def experiment_cfg() -> pl.ExperimentConfig:
    """Config in-sample de la section 4, réutilisée aux sections 5 à 8."""
    return pl.ExperimentConfig(
        universe=pl.StratifiedBySector(20),
        frequency="daily",
        return_mode="simple",
        cov_estimator=pl.EWMACovariance(0.94),
        objective="max_sharpe",
        optimizer=pl.CVXPYOptimizer(),
        long_only=True,
        w_max=0.15,
        risk_free_annual=RF,
    )


@pytest.fixture(scope="session")
def bt_cfg() -> WalkForwardBacktestConfig:
    return WalkForwardBacktestConfig(
        estimation_window=252, holding_period=21, transaction_cost_bps=10.0, frequency="daily"
    )
