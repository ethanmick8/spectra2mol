"""Evaluation protocol: identity matching, unique-valid ranking, paired statistics."""
import json

import numpy as np
import pandas as pd
import pytest

from matformer.evaluation.metrics import aggregate, compare, mcnemar_exact, per_sample_table
from matformer.scripts.eval.evaluate import main as evaluate_main


def test_unique_valid_ranking_vs_raw():
    # invalid beam and two spellings of ethanol occupy raw ranks 1-3; target is 4th raw
    t = per_sample_table(["CCCO"], [["C1CC", "CCO", "OCC", "CCCO", "CCCCO"]])
    r = t.iloc[0]
    assert r.raw_hit_rank == 4 and r.hit_rank == 2                  # unique valid: [CCO, CCCO, ...]
    assert r.n_valid_beams == 4 and r.n_unique_valid == 3
    assert not r.top1 and r.top5 and not r.top1_raw and r.top5_raw
    assert r.top1_smiles == "CCO" and not r.formula_match


def test_identity_ignores_representation_and_stereo_by_default():
    from rdkit import Chem
    other_spelling = Chem.MolToSmiles(Chem.MolFromSmiles("C[C@H](N)C(=O)O"), rootedAtAtom=2)
    assert other_spelling != "C[C@H](N)C(=O)O"
    t = per_sample_table(["C[C@H](N)C(=O)O"], [[other_spelling]])
    assert t.top1.item() and t.top1_stereo.item()                    # same molecule
    t = per_sample_table(["C[C@H](N)C(=O)O"], [["C[C@@H](N)C(=O)O"]])
    assert t.top1.item() and not t.top1_stereo.item()               # enantiomer: hit without stereo
    t = per_sample_table(["CC(=O)[O-].[Na+]"], [["CC(=O)O"]])
    assert t.top1.item()                                              # salt form standardised


def test_aggregate_counts_and_similarity():
    t = per_sample_table(["CCO", "CCN", "c1ccccc1"], [["CCO"], ["CCC", "CCN"], ["xx"]])
    a = aggregate(t, n_boot=200)
    assert a["n"] == 3 and a["top1"]["hits"] == 1 and a["top5"]["hits"] == 2
    assert a["n_incorrect_valid_top1"] == 1                           # CCN → CCC
    assert a["tanimoto_morgan2_2048_mean_all"] == pytest.approx(
        (1.0 + t.tanimoto_morgan2_2048.iloc[1] + 0.0) / 3)
    assert a["tanimoto_morgan2_2048_mean_incorrect"] == pytest.approx(t.tanimoto_morgan2_2048.iloc[1])


def test_mcnemar_exact():
    a = np.array([1, 1, 1, 1, 0, 0, 0, 0, 1, 1], bool)
    b = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1], bool)
    r = mcnemar_exact(a, b)
    assert (r["a_only"], r["b_only"]) == (0, 4) and r["p"] == pytest.approx(2 * 0.5 ** 4)
    assert mcnemar_exact(a, a)["p"] == 1.0


def test_paired_compare_requires_same_molecules():
    a = per_sample_table(["CCO", "CCN"], [["CCO"], ["CCC"]])
    b = per_sample_table(["CCN", "CCO"], [["CCN"], ["CCO"]])
    c = compare(a, b, n_boot=200)
    assert c["top1"]["diff"] == pytest.approx(0.5) and c["top1"]["mcnemar"]["b_only"] == 1
    with pytest.raises(ValueError):
        compare(a, per_sample_table(["CCC"], [["CCC"]]))


def test_cli_single_seeds_and_compare(tmp_path):
    def write(name, preds):
        pd.DataFrame({"index": range(3), "target": ["CCO", "CCN", "CCCl"], "preds": preds,
                      "scores": [[0.0] * len(p) for p in preds]}).to_parquet(tmp_path / name)
        return str(tmp_path / name)
    a = write("a.parquet", [["CCO", "CC"], ["CCC", "CCN"], ["CCBr", "CCCl"]])
    b = write("b.parquet", [["CCO"], ["CCN"], ["CCCl"]])
    evaluate_main([a, b, "--out", str(tmp_path / "m.json"), "--n-boot", "100"])
    m = json.load(open(tmp_path / "m.json"))
    assert m["runs"][a]["top1"]["hits"] == 1 and m["runs"][b]["top1"]["hits"] == 3
    assert m["across_runs"]["top1"]["mean"] == pytest.approx(2 / 3)
    evaluate_main(["--compare", a, b, "--out", str(tmp_path / "c.json"), "--n-boot", "100"])
    assert json.load(open(tmp_path / "c.json"))["top1"]["diff"] == pytest.approx(2 / 3)


def test_infonce_masks_same_molecule_negatives():
    import torch
    from matformer.utils.losses import InfoNCEComp
    torch.manual_seed(0)
    s = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
    spec = torch.randn(3, 5)
    comp = InfoNCEComp()
    # rows 0 and 1 are the same molecule (identical spectrum): their cross terms are not negatives
    r = comp(s, s.clone(), spec[[0, 0, 1, 2]])
    assert float(r["masked_negatives_per_row"]) == 0.5
    distinct = comp(s, s.clone(), spec[[0, 1, 2, 0]][[0, 1, 2, 2]] * 0 + torch.arange(4.)[:, None])
    assert float(distinct["masked_negatives_per_row"]) == 0.0
    assert float(r["loss"]) < float(comp(s, s.clone(), None)["loss"])
