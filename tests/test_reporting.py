"""`portfolio_lab/reporting.py` : ligne « Taux sans risque (annuel) » de `RunReport.capture`."""

from __future__ import annotations

from dataclasses import replace

import pytest

import portfolio_lab as pl


@pytest.mark.parametrize(
    ("bt_rf", "avec_base", "attendu"),
    [
        (None, True, "non fixé : 4.00% via run_walk_forward (config d'expérience), "
                     "0.00% en appel direct"),
        (None, False, "non fixé : taux de la config via run_walk_forward, 0.00% en appel direct"),
        (0.0, True, "0.00%"),
        (0.02, True, "2.00%"),
    ],
)
def test_capture_taux_sans_risque(tmp_path, bt_cfg, experiment_cfg, bt_rf, avec_base,
                                  attendu) -> None:
    rep = pl.RunReport("rf", results_dir=str(tmp_path)).capture(
        bt_cfg=replace(bt_cfg, risk_free_annual=bt_rf),
        base_config=experiment_cfg if avec_base else None,
    )
    # Lu avant le rendu Markdown, dont la forme dépend de la présence de `tabulate`.
    assert rep._params["Taux sans risque (annuel)"] == attendu
    assert attendu in rep.to_markdown()
