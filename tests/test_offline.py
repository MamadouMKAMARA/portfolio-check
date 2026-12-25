"""Garde « hors ligne » de `conftest.py` : la suite ne peut pas toucher le réseau.

La garde lève une ``BaseException`` (pas une ``Exception``) : chaque test vérifie aussi
qu'un ``except Exception`` du code appelé ne peut pas l'avaler.
"""

from __future__ import annotations

import socket

import pytest

import portfolio_lab as pl

BLOCKED = "accès réseau interdit"


def _assert_blocked(excinfo: pytest.ExceptionInfo) -> None:
    assert type(excinfo.value).__name__ == "NetworkAccessBlocked"
    assert not isinstance(excinfo.value, Exception)


def test_outbound_connection_is_refused() -> None:
    # 192.0.2.1 : adresse de documentation (TEST-NET-1), aucune résolution DNS nécessaire.
    with pytest.raises(BaseException, match=BLOCKED) as excinfo:
        socket.create_connection(("192.0.2.1", 80), timeout=1)
    _assert_blocked(excinfo)


def test_loopback_is_refused_too() -> None:
    """Un proxy HTTP sur 127.0.0.1 laisserait sinon passer yfinance / Wikipédia."""
    with pytest.raises(BaseException, match=BLOCKED) as excinfo:
        socket.create_connection(("127.0.0.1", 9), timeout=1)
    _assert_blocked(excinfo)


def test_connect_ex_and_dns_are_refused() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        with pytest.raises(BaseException, match=BLOCKED):
            sock.connect_ex(("127.0.0.1", 9))
    with pytest.raises(BaseException, match=BLOCKED):
        socket.getaddrinfo("en.wikipedia.org", 443)


def test_curl_cffi_is_refused() -> None:
    """curl_cffi (backend HTTP de yfinance) se connecte en C, hors de `socket.connect`."""
    requests = pytest.importorskip("curl_cffi.requests")
    with pytest.raises(BaseException, match=BLOCKED) as excinfo:
        requests.get("http://127.0.0.1:9/", timeout=1)
    _assert_blocked(excinfo)


def test_download_prices_is_refused() -> None:
    """`data.download_prices` → `yf.download` : refusé avant tout thread de yfinance."""
    pytest.importorskip("yfinance")
    with pytest.raises(BaseException, match=BLOCKED) as excinfo:
        pl.download_prices(["AAPL"], start="2024-01-02", end="2024-01-10")
    _assert_blocked(excinfo)


def test_sp500_fallback_does_not_swallow_the_guard(capsys) -> None:
    """`data.py` : le `except Exception` du repli Wikipédia ne masque plus la garde."""
    pytest.importorskip("requests")
    with pytest.raises(BaseException, match=BLOCKED) as excinfo:
        pl.get_sp500_constituents()
    _assert_blocked(excinfo)
    assert "[FALLBACK]" not in capsys.readouterr().out
