"""Fragment-level evaluation: multiset recall, error categories, pooling, engine coverage."""
from collections import Counter

import numpy as np
import pandas as pd

from matformer.evaluation import fragments as fr


def _run(targets, beams, name="r"):
    cache = fr.FragmentCache("sp3")
    return fr.run_fragments(pd.DataFrame({"target": targets, "preds": beams}), cache, name)


def test_multiset_recall_counts_repeated_fragments():
    # dichlorobenzene target, monochloro prediction: one of two *Cl instances recovered
    t = Counter({("*Cl", "aromatic_substituent"): 2, ("*c1ccc(*)cc1", "aromatic"): 1})
    p = Counter({("*Cl", "aromatic_substituent"): 1, ("*c1ccccc1", "aromatic"): 1})
    rec, prec, f1, nt, n_p, sh = fr._prf(t, p)
    assert (nt, n_p, sh) == (3, 2, 1)
    assert np.isclose(rec, 1 / 3) and np.isclose(prec, 1 / 2)


def test_error_categories_and_formula_relation():
    rf = _run(["CCCCO", "Clc1ccc(Cl)cc1", "CCCCO"], [["CCCCCO"], ["Clc1ccccc1Cl"], ["CCCC(=O)O"]])
    s = fr.sample_table(rf)
    assert list(s.category) == ["same_fragments", "one_swap", "one_swap"]
    assert list(s.formula_relation) == ["homolog", "isomer", "other"]
    assert not s.exact.any()


def test_exact_and_invalid_candidates():
    rf = _run(["CCO", "CCO"], [["OCC"], ["C1CC"]])
    s = fr.sample_table(rf)
    assert s.category.tolist() == ["exact", "no_valid"]
    assert s.recall.tolist()[1] == 0.0


def test_full_coverage_keeps_ring_behind_bridging_ch2():
    # benzyl ester: the CH2 bridges ring and ester; the legacy engine default drops the ring
    smi = "C=CCOC(=O)Cc1ccccc1"
    new = fr._sp3_chunk([smi])[smi]
    old = fr._sp3_legacy_chunk([smi])[smi]
    assert any(lab == "aromatic" for _, lab in new)
    assert not any(lab == "aromatic" for _, lab in old)


def test_disconnected_ring_cores_are_split():
    smi = "c1ccc(Oc2ccccc2)cc1"
    frags = fr._sp3_chunk([smi])[smi]
    assert all("." not in f for f, _ in frags)
    assert sum(lab == "aromatic" for _, lab in frags) == 2


def test_seed_pooling_and_bootstrap_shapes():
    targets = ["CCCCO", "Clc1ccc(Cl)cc1", "CC#N"]
    a = _run(targets, [["CCCCO"], ["Clc1ccccc1"], ["CC#N"]], "s1")
    b = _run(targets, [["CCCO"], ["Clc1ccc(Cl)cc1"], ["CCN"]], "s2")
    M = fr.fragment_matrices([a, b])
    assert M.n_seeds == 2
    assert (M.hit1 <= M.target * 2).all()
    W = fr.bootstrap_weights(len(targets), 50)
    ft = fr.fragment_table(M, W)
    cl = ft.set_index(["fragment", "label"]).loc[("*Cl", "aromatic_substituent")]
    assert cl.n_test_inst == 2 and np.isclose(cl.recall_top1, 3 / 4)   # 1 of 2, then 2 of 2
    o = fr.overall_summary(M, [fr.sample_table(a), fr.sample_table(b)], W)
    assert 0 <= o["micro_recall_top1"][0] <= 1 and len(o["per_seed"]["exact_top1"]) == 2
