"""Table building from per-sample predictions.

The last test recomputes every NIST cell of the paper's tables from the released predictions and compares it with
the published value; it runs when MATFORMER_PAPER_OUTPUTS points at the outputs archive (predictions/,
redecode_b10/, mma/, alberts/).
"""
import os

import pandas as pd
import pytest

from matformer.paper import ledger
from matformer.paper.tables import build, report, score_file, sources_from_ledger

OUTPUTS = os.environ.get("MATFORMER_PAPER_OUTPUTS")


def test_score_file(tmp_path):
    pred = pd.DataFrame({
        "index": [1, 0, 2],
        "target": ["CCO", "c1ccccc1", "CCN"],
        # second candidate list: an invalid SMILES and a different spelling of the target (distinct-valid rule)
        "preds": [["CCC", "OCC"] + ["C"] * 8, ["C1=CC=CC=C1"] + ["C"] * 9, ["xx", "CC", "NCC"] + ["C"] * 7],
    })
    f = tmp_path / "p.parquet"
    pred.to_parquet(f)
    s = score_file(str(f))
    assert s["n"] == 3
    assert s["top1"] == pytest.approx(100 / 3)        # only benzene at rank 1
    assert s["top5"] == pytest.approx(100.0)          # OCC = CCO at rank 2; NCC = CCN at rank 2 of the valid ones


@pytest.mark.skipif(not OUTPUTS, reason="set MATFORMER_PAPER_OUTPUTS to the outputs archive")
def test_paper_nist_cells_reproduce():
    sources = sources_from_ledger(ledger.read(), OUTPUTS)
    result = build(sources, nist_only=True, workers=os.cpu_count() or 4)
    text, bad = report(result)
    assert bad == 0, text  # cells 0.1 off (published from an earlier rounding) are listed but allowed
