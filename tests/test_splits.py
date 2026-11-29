"""Split manifests and the data module's use of them: no molecule spans two splits,
cross-dataset exclusion works, and the test set is never the validation set."""
import numpy as np
import pandas as pd
import pytest

from matformer.data_modules.base import SmilesDataModule
from matformer.scripts.data.make_splits import build_manifest, main as make_splits_main
from matformer.utils.chem_identity import molecule_key, murcko_scaffold

ALCOHOLS = ["C" * n + "O" for n in range(1, 41)]                 # 40 acyclic molecules
RINGS = [f"c1ccccc1{'C' * n}O" for n in range(1, 21)]            # 20 molecules, one scaffold


def test_identity_key_merges_representations():
    # different SMILES strings, salt form and enantiomers → one molecule
    assert molecule_key("OCC") == molecule_key("CCO") == molecule_key("CC[O-].[Na+]")
    assert molecule_key("C[C@H](N)C(=O)O") == molecule_key("C[C@@H](N)C(=O)O")
    assert molecule_key("C[C@H](N)C(=O)O", "inchikey") != molecule_key("C[C@@H](N)C(=O)O", "inchikey")
    assert molecule_key("not a smiles") is None
    assert murcko_scaffold("c1ccccc1CCO") == "c1ccccc1" and murcko_scaffold("CCO") == ""


def _manifest(smiles, **kw):
    kw = {"scheme": "random", "fractions": (0.8, 0.1, 0.1), "seed": 0, "key_mode": "inchikey_nostereo",
          "exclude_keys": {}, "exclude_flags": [], "multi_spectra": "first", "workers": 1, **kw}
    return build_manifest(pd.DataFrame({"smiles": smiles}), **kw)


def test_random_manifest_groups_duplicates_and_excludes():
    smiles = ALCOHOLS + ["OCC", "CCO", "bad((", "OCCC"]          # 2 extra ethanol forms, 1 invalid
    m = _manifest(smiles, multi_spectra="all", exclude_keys={"other": {molecule_key("CCCCO")}})
    kept = m[m.split != "excluded"]
    assert (kept.groupby("key").split.nunique() == 1).all()
    assert m.loc[m.smiles.isin(["CCO", "OCC"]), "split"].nunique() == 1  # ethanol forms together
    assert m.loc[m.smiles == "bad((", "reason"].item() == "invalid"
    assert m.loc[m.smiles == "CCCCO", "reason"].item() == "overlap:other"
    first = _manifest(smiles)
    assert (first.reason == "duplicate").sum() == 3                # OCC, CCO (ethanol) + OCCC (propanol)
    counts = first[first.split != "excluded"].split.value_counts()
    assert counts["train"] == 32 and counts["val"] == 4 and counts["test"] == 4  # 40 unique molecules


def test_scaffold_manifest_keeps_scaffolds_together_and_is_deterministic():
    m1 = _manifest(ALCOHOLS + RINGS, scheme="scaffold", seed=1)
    m2 = _manifest(ALCOHOLS + RINGS, scheme="scaffold", seed=99)
    assert m1.split.tolist() == m2.split.tolist()                  # no randomness
    assert (m1.groupby("group").split.nunique() == 1).all()
    assert set(m1.loc[m1.smiles.isin(ALCOHOLS), "split"]) == {"train"}  # largest group first


def test_cli_writes_manifest_and_summary(tmp_path):
    src = tmp_path / "d.parquet"
    pd.DataFrame({"smiles": ALCOHOLS, "flag": [0] * 39 + [-1]}).to_parquet(src)
    make_splits_main(["--data", str(src), "--name", "x", "--out-dir", str(tmp_path),
                      "--exclude-flag", "-1", "--workers", "1"])
    m = pd.read_parquet(tmp_path / "x.parquet")
    assert m.row_idx.tolist() == list(range(40)) and m.reason.iloc[-1] == "flag"
    assert (tmp_path / "x.json").exists()


def _dm(**attrs):
    dm = SmilesDataModule.__new__(SmilesDataModule)
    defaults = dict(smiles_column="smiles", split_manifest=None, split_fractions=(0.8, 0.1, 0.1),
                    split_seed=0, fold_index=None, n_folds=5, split_summary={})
    for k, v in {**defaults, **attrs}.items():
        setattr(dm, k, v)
    return dm


def test_datamodule_uses_manifest_and_rejects_mismatch(tmp_path):
    df = pd.DataFrame({"smiles": ALCOHOLS, "y": list(np.zeros((40, 3)))})
    m = _manifest(ALCOHOLS)
    path = tmp_path / "m.parquet"
    m.to_parquet(path)
    tr, va, te = _dm(split_manifest=str(path))._split_molecule_data(df)
    assert (len(tr), len(va), len(te)) == (32, 4, 4)
    assert not set(te.smiles) & set(va.smiles) and not set(te.smiles) & set(tr.smiles)
    assert set(te.smiles) == set(m.loc[m.split == "test", "smiles"])
    with pytest.raises(ValueError):
        _dm(split_manifest=str(path))._split_molecule_data(df.iloc[::-1].reset_index(drop=True))


def test_datamodule_legacy_split_has_independent_test():
    df = pd.DataFrame({"smiles": ALCOHOLS + ALCOHOLS[:5], "y": list(np.zeros((45, 3)))})
    tr, va, te = _dm()._split_molecule_data(df)
    assert len(tr) + len(va) + len(te) == 40                        # string duplicates removed
    assert len(te) > 0 and not set(te.smiles) & (set(va.smiles) | set(tr.smiles))


def test_kfold_keeps_test_fixed(tmp_path):
    df = pd.DataFrame({"smiles": ALCOHOLS, "y": list(np.zeros((40, 3)))})
    path = tmp_path / "m.parquet"
    _manifest(ALCOHOLS).to_parquet(path)
    tests = {tuple(_dm(split_manifest=str(path), fold_index=f)._split_molecule_data(df)[2].smiles)
             for f in range(5)}
    assert len(tests) == 1


def test_repo_manifests_match_their_summaries():
    import json, pathlib
    root = pathlib.Path(__file__).resolve().parents[1] / "splits"
    for csv in sorted(root.glob("*.csv*")):
        name = csv.name.split(".")[0]
        if name == "nist_webbook_manifest":  # retrieval manifest, checked below
            continue
        m = pd.read_csv(csv, keep_default_na=False)
        flow = json.load(open(root / f"{name}.json"))["flow"]
        kept = m[m.split != "excluded"]
        assert len(m) == flow["rows"]
        assert {k: int((kept.split == k).sum()) for k in ("train", "val", "test")} == flow["rows_by_split"]
        assert (kept.groupby("inchikey_nostereo").split.nunique() == 1).all()


def test_datamodule_reads_csv_manifest(tmp_path):
    df = pd.DataFrame({"smiles": ALCOHOLS, "y": list(np.zeros((40, 3)))})
    path = tmp_path / "m.csv.gz"
    _manifest(ALCOHOLS).to_csv(path, index=False)
    tr, va, te = _dm(split_manifest=str(path))._split_molecule_data(df)
    assert (len(tr), len(va), len(te)) == (32, 4, 4)


def test_webbook_manifest_matches_the_nist_splits():
    """splits/nist_webbook_manifest.csv (WebBook IDs + fingerprints for retrieval) lists the NIST rows in the same
    order, with the same SMILES and split labels as the split manifests."""
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1] / "splits"
    w = pd.read_csv(root / "nist_webbook_manifest.csv", keep_default_na=False, dtype={"smiles": str})
    for name, col in (("nist_random", "split_random"), ("nist_scaffold", "split_scaffold")):
        m = pd.read_csv(root / f"{name}.csv", keep_default_na=False, dtype={"smiles": str})
        assert (w["row_idx"].values == m["row_idx"].values).all() and (w["smiles"].values == m["smiles"].values).all()
        assert (w[col].values == m["split"].values).all(), name
    assert w["nist_id"].str.match(r"^[A-Z]\d+$").all() and w["fp_max"].gt(0).all()
