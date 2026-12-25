"""B-048 : `scripts/recalcul_readme.py`, sur prix simulés et hors ligne."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import portfolio_lab as pl
from portfolio_lab.data import save_constituents_snapshot

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "recalcul_readme.py"
NAME = "synthetique_2026-12-23"
SECTORS = ["Energy", "Financials", "Health Care", "Industrials", "Materials", "Utilities"]
# 18 titres : les deux sélecteurs (80 et 100) les prennent tous.
CONSTITUENTS = pd.DataFrame({"sector": [s for s in SECTORS for _ in range(3)]},
                            index=pd.Index([f"T{i:02d}" for i in range(18)], name="ticker"))


def load_script():
    spec = importlib.util.spec_from_file_location("recalcul_readme", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def full_panel() -> pd.DataFrame:
    return pl.make_synthetic_prices(CONSTITUENTS, "2012-01-02", "2013-07-12", seed=7)


def gappy_panel() -> pd.DataFrame:
    """Un titre tardif, un coté 10 séances après le début, un trou court."""
    p = full_panel()
    p.iloc[:150, 0] = np.nan
    p.iloc[:10, 1] = np.nan
    p.iloc[200:205, 2] = np.nan
    return p


def make_root(root: Path, prices: pd.DataFrame, *, source="synthetique",
              constituents="constituants") -> Path:
    save_constituents_snapshot(CONSTITUENTS, root / "data" / "snapshots" / "constituants.csv")
    pl.save_snapshot(prices, NAME, root, source=source, constituents=constituents,
                     created="2026-12-23")
    return root


def run(root: Path, *extra: str, snapshot: str = NAME, out: str = "out.md",
        cache: str = "parts") -> tuple[int, Path]:
    path = root / out
    code = load_script().main(["--snapshot", snapshot, "--root", str(root), "--sortie",
                               str(path), "--cache", str(root / cache), *extra])
    return code, path


def parts(root: Path, cache: str = "parts") -> dict:
    return {f.stem: json.loads(f.read_text(encoding="utf-8"))
            for f in (root / cache).rglob("*.json")}


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    """Un calcul complet, partagé par les tests qui ne font que le lire."""
    root = make_root(tmp_path_factory.mktemp("complet"), gappy_panel())
    code, out = run(root)
    assert code == 0
    return root, out


# -------------------------------------------------------------- reproductibilité
def test_two_launches_give_identical_bytes(tmp_path):
    root = make_root(tmp_path, gappy_panel())
    outputs = []
    for seed in ("1", "2"):
        out = root / f"{seed}.md"
        subprocess.run([sys.executable, str(SCRIPT), "--snapshot", NAME, "--root", str(root),
                        "--sortie", str(out), "--cache", str(root / f"parts{seed}")],
                       check=True, cwd=tmp_path, env={**os.environ, "PYTHONHASHSEED": seed})
        outputs.append(out.read_bytes())
    assert outputs[0] == outputs[1]


def test_runs_offline(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("téléchargement demandé")

    real = pl.get_sp500_constituents

    def only_snapshot(snapshot=None):
        assert snapshot is not None, "constituants demandés à Wikipédia"
        return real(snapshot)

    monkeypatch.setattr(pl, "download_prices", refuse)
    monkeypatch.setattr(pl, "get_sp500_constituents", only_snapshot)
    code, out = run(make_root(tmp_path, gappy_panel()), "--partie", "mu-apres-ic")
    assert code == 0 and not out.exists()
    assert list(parts(tmp_path)) == ["mu-apres-ic"]


def test_resumed_run_gives_the_same_bytes(tmp_path, done, monkeypatch):
    _, fresh = done
    root = make_root(tmp_path, gappy_panel())
    assert run(root, "--partie", "sigma-avant-stats")[0] == 0
    module = load_script()
    computed = []
    real = module.compute_part
    monkeypatch.setattr(module, "compute_part",
                        lambda name, *a: computed.append(name) or real(name, *a))
    out = root / "out.md"
    assert module.main(["--snapshot", NAME, "--root", str(root), "--sortie", str(out),
                        "--cache", str(root / "parts")]) == 0
    assert computed and "sigma-avant-stats" not in computed
    assert out.read_bytes() == fresh.read_bytes()


# ------------------------------------------------------------------------ refus
def assert_refused(code: int, out: Path, capsys, *words: str):
    message = capsys.readouterr().err
    assert code != 0 and not out.exists()
    for word in words:
        assert word in message


def test_missing_snapshot_is_refused(tmp_path, capsys):
    code, out = run(make_root(tmp_path, full_panel()), snapshot="yfinance_2026-12-30")
    assert_refused(code, out, capsys, "yfinance_2026-12-30")


def test_wrong_fingerprint_is_refused(tmp_path, capsys):
    root = make_root(tmp_path, full_panel())
    path = root / "data" / "manifests" / f"{NAME}.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["sha256"] = "0" * 64
    path.write_text(json.dumps(manifest), encoding="utf-8")
    code, out = run(root)
    assert_refused(code, out, capsys, "empreinte")


def test_snapshot_without_constituents_is_refused(tmp_path, capsys):
    code, out = run(make_root(tmp_path, full_panel(), constituents=None))
    assert_refused(code, out, capsys, "constituants")


def test_ticker_missing_from_the_snapshot_is_refused(tmp_path, capsys):
    code, out = run(make_root(tmp_path, full_panel().drop(columns="T05")))
    assert_refused(code, out, capsys, "T05")


# ----------------------------------------------------- titres troués, prix bruts
def with_gap(length: int, *, column: int = 3) -> pd.DataFrame:
    p = full_panel()
    p.iloc[100:100 + length, column] = np.nan
    return p


def test_twenty_missing_sessions_pass(tmp_path):
    code, _ = run(make_root(tmp_path, with_gap(20)), "--partie", "mu-apres-ic")
    assert code == 0


@pytest.mark.parametrize("panel", ["trou", "radie"])
def test_more_than_twenty_missing_sessions_stop(tmp_path, capsys, monkeypatch, panel):
    p = with_gap(21)
    if panel == "radie":
        p = full_panel()
        p.iloc[-21:, 3] = np.nan
    cleaned = []
    for name in ("clean_prices", "clean_prices_in_sample"):
        monkeypatch.setattr(pl, name, lambda *a, **k: cleaned.append(1))
    code, out = run(make_root(tmp_path, p))
    assert_refused(code, out, capsys, "T03", "21")
    assert not cleaned, "le contrôle doit précéder tout nettoyage"
    assert not parts(tmp_path)


def test_threshold_is_a_parameter(tmp_path, capsys):
    root = make_root(tmp_path, with_gap(6))
    code, out = run(root, "--seuil-absence", "5")
    assert_refused(code, out, capsys, "T03")


def test_empty_column_stops_unless_declared(tmp_path, capsys):
    p = full_panel()
    p["T03"] = np.nan
    root = make_root(tmp_path, p)
    code, out = run(root)
    assert_refused(code, out, capsys, "T03")
    code, out = run(root, "--sans-cotation", "T03", "--partie", "mu-apres-ic")
    assert code == 0


# ---------------------------------------------- prix répétés, cotation américaine
def with_repeats(share: float, *, rows=slice(0, 260), ticker="T04") -> pd.DataFrame:
    """`ticker` répète son prix de la veille dans une part `share` des séances de `rows`."""
    p = full_panel()
    block = p[ticker].iloc[rows].to_numpy().copy()
    keep = np.random.default_rng(1).random(len(block)) >= share
    keep[0] = True
    p.iloc[rows, p.columns.get_loc(ticker)] = pd.Series(block).where(keep).ffill().to_numpy()
    return p


def test_repeated_prices_stop(tmp_path, capsys):
    code, out = run(make_root(tmp_path, with_repeats(0.5)))
    assert_refused(code, out, capsys, "T04", "répété")


def test_a_few_repeated_prices_pass(tmp_path):
    root = make_root(tmp_path, with_repeats(0.10))
    assert run(root, "--partie", "mu-apres-ic")[0] == 0


def test_repeated_prices_threshold_is_a_parameter(tmp_path, capsys):
    root = make_root(tmp_path, with_repeats(0.10))
    code, out = run(root, "--seuil-prix-repetes", "5")
    assert_refused(code, out, capsys, "T04")


def test_prices_before_the_us_listing_are_ignored(tmp_path, monkeypatch):
    """Les mêmes prix masqués vont aux deux nettoyages ; le snapshot brut ne change pas."""
    raw = with_repeats(0.5, rows=slice(0, 100))
    root = make_root(tmp_path, raw)
    module = load_script()
    listing = str(raw.index[100].date())
    monkeypatch.setattr(module, "US_LISTING", {"T04": listing, "ABSENT": "2012-01-02"})
    inputs = module.load_inputs(NAME, root, 20, set())
    want = raw.copy()
    want.iloc[:100, 4] = np.nan
    # L'unité des dates (ns ou µs) dépend de la version de pandas : sans importance ici.
    same = dict(check_freq=False, check_names=False, check_index_type=False)
    pd.testing.assert_frame_equal(inputs["raw"], want, **same)
    pd.testing.assert_frame_equal(pl.load_snapshot(NAME, root), raw, **same)
    assert "T04" in inputs["check"] and listing in inputs["check"]
    assert "ABSENT" not in inputs["check"]


def test_us_listing_dates():
    assert load_script().US_LISTING == {"AMCR": "2019-06-11", "SW": "2024-07-08"}


# ------------------------------------------------------------------ avant/après
def test_before_and_after_differ_only_by_the_cleaning(tmp_path, monkeypatch):
    seen = {}
    for name in ("clean_prices", "clean_prices_in_sample"):
        real = getattr(pl, name)

        def spy(prices, *a, _name=name, _real=real, **k):
            assert not a and not k, "réglage de nettoyage non prévu"
            seen.setdefault(_name, []).append(prices.copy())
            return _real(prices)

        monkeypatch.setattr(pl, name, spy)
    root = make_root(tmp_path, full_panel())  # sans trou : les deux nettoyages coïncident
    assert run(root)[0] == 0
    before, after = seen["clean_prices_in_sample"], seen["clean_prices"]
    assert len(before) == len(after) == 7  # 4 blocs Σ et 3 blocs μ
    for a, b in zip(before, after):
        pd.testing.assert_frame_equal(a, b)
    p = parts(root)
    for name in [n for n in p if "-avant-" in n]:
        before, after = p[name], p[name.replace("-avant-", "-apres-")]
        if "info" in before:  # seul le libellé de la ligne dit « avant » ou « après »
            before["info"].pop("index")
            after["info"].pop("index")
        assert before == after, name


def test_gaps_make_before_and_after_differ(done):
    p = parts(done[0])
    assert p["mu-avant-ic"] != p["mu-apres-ic"]
    assert p["sigma-avant-minvar"] != p["sigma-apres-minvar"]


def test_covariance_mu_is_a_parameter(tmp_path, done):
    root = make_root(tmp_path, gappy_panel())
    for name in ("sigma-apres-maxsharpe", "sigma-apres-minvar"):
        assert run(root, "--partie", name, "--mu-covariance", "sample")[0] == 0
    changed, reference = parts(root), parts(done[0])
    assert changed["sigma-apres-maxsharpe"] != reference["sigma-apres-maxsharpe"]
    assert changed["sigma-apres-minvar"] == reference["sigma-apres-minvar"]


def test_turnover_column_is_what_the_engine_traded(done):
    """B-056 : la rotation vient du moteur, pas de l'écart entre cibles (nul pour 1/N)."""
    root, out = done
    table = parts(root)["sigma-apres-strategies"]["perf"]
    column = table["columns"].index("rotation réelle")
    assert table["data"][table["index"].index("1/N")][column] > 1e-3
    history = pd.DataFrame({"rebalance": [1, 0, 1, 1], "turnover": [1.0, 0.0, 0.2, 0.4]})
    assert load_script().traded_per_rebalance(history) == pytest.approx(0.3)
    # Tableaux : deux stratégies, max_utility, deux « on ne change que Σ ».
    header = [line for line in out.read_text(encoding="utf-8").splitlines()
              if "Rotation par rebalancement avant" in line]
    assert len(header) == 5


# --------------------------------------------------------------------- Markdown
def test_markdown_cites_snapshot_settings_and_commit(done):
    root, out = done
    text = out.read_text(encoding="utf-8")
    manifest = pl.list_snapshots(root)[0]
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], check=True,
                            capture_output=True, text=True).stdout.strip()
    for expected in (NAME, manifest.sha256, "constituants", commit, "252", "21", "10 bps",
                     "4 %", "EWMAMean(lam=0.97)", "SampleMean", "20 séances", "seed=42",
                     "clean_prices_in_sample", "RollingMean", "Ledoit-Wolf"):
        assert expected in text, expected
    assert str(root) not in text


def test_simulated_output_is_marked_everywhere(done, tmp_path):
    text = done[1].read_text(encoding="utf-8")
    titles = [line for line in text.splitlines() if line.startswith("#")]
    assert titles and all("DONNÉES SIMULÉES" in line for line in titles)
    root = make_root(tmp_path, full_panel())
    default = load_script().default_output(root, pl.list_snapshots(root)[0])
    assert "SIMULE" in default.name and default.parent == root / "results"


def test_real_source_is_not_marked(tmp_path):
    root = make_root(tmp_path, full_panel(), source="yfinance")
    code, out = run(root)
    assert code == 0
    assert "SIMUL" not in out.read_text(encoding="utf-8")


def test_saved_parts_are_dropped_when_the_code_changes(tmp_path, monkeypatch):
    module = load_script()
    source = tmp_path / "portfolio_lab" / "moteur.py"
    source.parent.mkdir()
    source.write_text("a = 1\n", encoding="utf-8")
    monkeypatch.setattr(module, "REPO", tmp_path)
    inputs = {"manifest": type("M", (), {"sha256": "x"}), "constituents_sha256": "y"}
    first = module.parts_key(inputs, "sample", "sample")
    source.write_text("a = 2\n", encoding="utf-8")
    assert module.parts_key(inputs, "sample", "sample") != first


def test_ic_reports_the_windows_where_it_is_defined(tmp_path, monkeypatch):
    """μ identique pour tous les titres : l'IC n'existe pas et la moyenne sauterait la fenêtre."""
    class Constant(pl.SampleMean):
        def estimate(self, returns):
            return np.zeros(returns.shape[1])

    root = make_root(tmp_path, gappy_panel())
    module = load_script()
    monkeypatch.setitem(module.MEANS, "Constant", Constant())
    inputs = module.load_inputs(NAME, root, 20, set())
    table = module.compute_part("mu-apres-ic", inputs, "sample", "sample")["ic"]
    rows = {i: dict(zip(table["columns"], row))
            for i, row in zip(table["index"], table["data"])}
    total = rows["SampleMean"]["fenêtres"]
    assert total > 0 and rows["SampleMean"]["fenêtres avec IC"] == total
    assert rows["Constant"]["fenêtres avec IC"] == 0 and rows["Constant"]["IC"] is None


def test_markdown_explains_ic_windows_and_the_gap(done):
    text = done[1].read_text(encoding="utf-8")
    for expected in ("Fenêtres avec IC avant", "n'est pas défini", "effet total du nettoyage",
                     "Rotation par rebalancement", "ne se compare ni"):
        assert expected in text, expected
