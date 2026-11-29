"""Evaluation protocol: every reported generation metric is computed here, from a
per-sample predictions table (one row per test molecule: target SMILES, ranked beams,
beam scores). The test callback and ``scripts/eval/evaluate.py`` both call ``evaluate``.

Protocol
  identity      ``utils.chem_identity`` keys; primary = InChIKey without stereo layers,
                secondary = full standard InChIKey (stereo-aware)
  candidates    beams in score order -> drop invalid SMILES -> drop repeats of a molecule
                already listed -> the first k remaining are the "top-k unique valid"
                candidates (primary Top-K). Raw Top-K (beams as produced, invalid and
                duplicate beams occupying ranks) is reported alongside.
  similarity    top-1 = first unique valid candidate. "all" averages over every sample
                (no valid candidate scores 0, a correct one 1); "incorrect" averages over
                samples whose valid top-1 is wrong (how close the misses are).
  uncertainty   percentile bootstrap over test molecules; model comparisons use paired
                resampling and an exact McNemar test on the per-molecule top-k hits.
"""
from dataclasses import dataclass, field
from math import comb
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, MACCSkeys, rdMolDescriptors

from ..utils.chem_identity import molecule_key, standardize

KS = (1, 5, 10)
FINGERPRINTS = {
    "morgan2_2048": lambda m: AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048),
    "maccs": lambda m: MACCSkeys.GenMACCSKeys(m),
    "rdkit": lambda m: Chem.RDKFingerprint(m),
}


@dataclass
class SampleEval:
    target_key: Optional[str]
    target_key_stereo: Optional[str]
    raw_keys: List[Optional[str]]              # key per raw beam (None = invalid)
    unique: List[str] = field(default_factory=list)          # unique valid keys, ranked
    unique_smiles: List[str] = field(default_factory=list)   # first beam SMILES of each
    unique_stereo: List[str] = field(default_factory=list)

    def hit_rank(self, stereo: bool = False) -> Optional[int]:
        """1-based rank of the target among unique valid candidates (None = not found)."""
        keys, tgt = (self.unique_stereo, self.target_key_stereo) if stereo else (self.unique, self.target_key)
        if tgt is None:
            return None
        try:
            return keys.index(tgt) + 1
        except ValueError:
            return None

    def raw_hit_rank(self) -> Optional[int]:
        if self.target_key is None:
            return None
        for i, k in enumerate(self.raw_keys):
            if k == self.target_key:
                return i + 1
        return None


def evaluate_sample(target: str, beams: Sequence[str]) -> SampleEval:
    ev = SampleEval(molecule_key(target), molecule_key(target, "inchikey"),
                    [molecule_key(b) for b in beams])
    seen = set()
    for b, k in zip(beams, ev.raw_keys):
        if k is None or k in seen:
            continue
        seen.add(k)
        ev.unique.append(k)
        ev.unique_smiles.append(b)
        ev.unique_stereo.append(molecule_key(b, "inchikey"))
    return ev


def _props(smiles: Optional[str]):
    mol = standardize(smiles) if smiles else None
    if mol is None:
        return None
    return {"formula": rdMolDescriptors.CalcMolFormula(mol), "mw": Descriptors.MolWt(mol),
            "ha": mol.GetNumHeavyAtoms(), "mol": mol}


def _tanimoto(m1, m2) -> Dict[str, float]:
    return {n: DataStructs.TanimotoSimilarity(f(m1), f(m2)) for n, f in FINGERPRINTS.items()}


def per_sample_table(targets: Sequence[str], beams: Sequence[Sequence[str]], ks=KS) -> pd.DataFrame:
    """One row per sample with hit flags and top-1 properties (input to every aggregate)."""
    rows = []
    for tgt, bs in zip(targets, beams):
        ev = evaluate_sample(tgt, list(bs))
        r = {"target": tgt, "target_key": ev.target_key, "n_beams": len(bs),
             "n_valid_beams": sum(k is not None for k in ev.raw_keys),
             "n_unique_valid": len(ev.unique),
             "n_unique_valid_top10_raw": len({k for k in ev.raw_keys[:10] if k is not None}),
             "hit_rank": ev.hit_rank(), "hit_rank_stereo": ev.hit_rank(stereo=True),
             "raw_hit_rank": ev.raw_hit_rank()}
        for k in ks:
            r[f"top{k}"] = r["hit_rank"] is not None and r["hit_rank"] <= k
            r[f"top{k}_stereo"] = r["hit_rank_stereo"] is not None and r["hit_rank_stereo"] <= k
            r[f"top{k}_raw"] = r["raw_hit_rank"] is not None and r["raw_hit_rank"] <= k
        for i in range(min(10, len(bs))):
            r[f"valid_rank{i + 1}"] = ev.raw_keys[i] is not None
        tp = _props(tgt)
        top1 = ev.unique_smiles[0] if ev.unique_smiles else None
        pp = _props(top1)
        r["top1_smiles"] = top1
        r["top1_valid"] = pp is not None
        if tp is not None and pp is not None:
            r["formula_match"] = pp["formula"] == tp["formula"]
            r["mw_abs_err"] = abs(pp["mw"] - tp["mw"])
            r["ha_abs_err"] = abs(pp["ha"] - tp["ha"])
            for n, v in _tanimoto(tp["mol"], pp["mol"]).items():
                r[f"tanimoto_{n}"] = v
        elif tp is not None:
            r["formula_match"] = False
            for n in FINGERPRINTS:
                r[f"tanimoto_{n}"] = 0.0
        mws = [p["mw"] for p in map(_props, ev.unique_smiles[:10]) if p is not None]
        r["mw_std_unique_top10"] = float(np.std(mws)) if len(mws) > 1 else 0.0
        rows.append(r)
    return pd.DataFrame(rows)


def bootstrap_ci(values: np.ndarray, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return (float("nan"), float("nan"))
    idx = np.random.default_rng(seed).integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def aggregate(table: pd.DataFrame, ks=KS, n_boot: int = 10_000) -> dict:
    """Aggregate metrics with integer counts, denominators and bootstrap CIs."""
    n = len(table)
    out = {"n": n}
    for k in ks:
        for suffix in ("", "_stereo", "_raw"):
            col = f"top{k}{suffix}"
            hits = int(table[col].sum())
            out[col] = {"hits": hits, "acc": hits / n if n else float("nan"),
                        "ci95": bootstrap_ci(table[col].to_numpy(), n_boot) if suffix == "" else None}
    out["validity_top1_raw"] = float(table.get("valid_rank1", pd.Series(dtype=float)).mean())
    out["validity_by_rank_raw"] = {i: float(table[f"valid_rank{i}"].mean())
                                   for i in range(1, 11) if f"valid_rank{i}" in table}
    out["top1_unique_valid_available"] = float(table["top1_valid"].mean())
    out["mean_unique_valid_in_beam"] = float(table["n_unique_valid"].mean())
    out["mean_unique_valid_in_top10_raw"] = float(table["n_unique_valid_top10_raw"].mean())
    out["frac_with_10_unique_valid"] = float((table["n_unique_valid"] >= 10).mean())
    out["mean_mw_std_unique_top10"] = float(table["mw_std_unique_top10"].mean())
    for col in ("formula_match",):
        if col in table:
            out[col] = float(table[col].astype(float).mean())
    for col in ("mw_abs_err", "ha_abs_err"):
        if col in table:
            out[f"{col}_mean_valid_top1"] = float(table[col].mean())
    # incorrect-only: samples whose (valid) top-1 candidate is not the target
    wrong_valid = table["top1_valid"].to_numpy(bool) & ~table["top1"].to_numpy(bool)
    out["n_incorrect_valid_top1"] = int(wrong_valid.sum())
    for name in FINGERPRINTS:
        col = f"tanimoto_{name}"
        if col in table:
            out[f"{col}_mean_all"] = float(table[col].fillna(0.0).mean())
            out[f"{col}_mean_incorrect"] = float(table.loc[wrong_valid, col].mean()) \
                if wrong_valid.any() else float("nan")
    return out


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict:
    """Exact two-sided McNemar test on paired binary outcomes."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    n = n01 + n10
    if n == 0:
        return {"a_only": n10, "b_only": n01, "p": 1.0}
    tail = sum(comb(n, i) for i in range(0, min(n01, n10) + 1)) / 2 ** n
    return {"a_only": n10, "b_only": n01, "p": float(min(1.0, 2 * tail))}


def compare(table_a: pd.DataFrame, table_b: pd.DataFrame, ks=KS, n_boot: int = 10_000,
            seed: int = 0) -> dict:
    """Paired comparison of two models on the same test molecules (b minus a)."""
    a = table_a.set_index("target_key")
    b = table_b.set_index("target_key")
    if set(a.index) != set(b.index):
        raise ValueError("models were evaluated on different test molecules")
    b = b.loc[a.index]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    out = {"n": len(a)}
    for k in ks:
        x, y = a[f"top{k}"].to_numpy(bool), b[f"top{k}"].to_numpy(bool)
        diff = y.astype(float) - x.astype(float)
        boots = diff[idx].mean(axis=1)
        out[f"top{k}"] = {"a": float(x.mean()), "b": float(y.mean()), "diff": float(diff.mean()),
                          "ci95": (float(np.quantile(boots, .025)), float(np.quantile(boots, .975))),
                          "mcnemar": mcnemar_exact(x, y)}
    return out


def summarize_seeds(results: Iterable[dict], ks=KS) -> dict:
    """Mean ± sd of top-k accuracy across seeds (one aggregate() dict per seed)."""
    results = list(results)
    out = {"n_seeds": len(results)}
    for k in ks:
        for suffix in ("", "_stereo", "_raw"):
            v = np.array([r[f"top{k}{suffix}"]["acc"] for r in results])
            out[f"top{k}{suffix}"] = {"mean": float(v.mean()),
                                      "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
    return out
