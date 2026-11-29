"""Fragment-level evaluation of generated structures (post hoc, from saved predictions).

Every molecule (test target, generated candidate, training molecule) is decomposed into a
*multiset* of fragments; a prediction recovers a target fragment instance when it contains
that fragment at least as many times. Two fragmenters are available:

``sp3``    the custom sp3-cut engine (``utils.smiles_analysis``): cut at acyclic sp3 carbons
           that bridge motifs, then strip ring substituents (full-coverage mode, see
           ``_sp3_chunk``; ``sp3_legacy`` reproduces the engine default used before). Each fragment is keyed by
           (canonical fragment SMILES, label) with label in {aliphatic, aromatic,
           non_aromatic_ring, aromatic_substituent, non_aromatic_ring_substituent}.
``brics``  RDKit BRICS partition (``BreakBRICSBonds``), dummy-atom environment numbers
           removed; keyed by (canonical fragment SMILES, "brics"). BRICS structural classes
           (``utils.brics_analysis.classify_brics_fragment``) are multi-label and attached
           separately.

Protocol (matches ``evaluation.metrics``)
  candidates  unique valid candidates in beam order (``metrics.evaluate_sample``); the
              *top-1* candidate is the primary prediction; "oracle@k" picks, per sample,
              the candidate among the first k with the highest fragment recall (an upper
              bound, never a reported accuracy).
  molecules   all SMILES are standardised (``chem_identity.standardize``) and written
              without stereo before fragmentation, so fragments ignore stereo like the
              identity key does.
  seeds       several prediction files of one model (seeds) are pooled: counts are summed
              over seeds, and the bootstrap resamples test molecules jointly across seeds.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger, rdBase

from ..utils.chem_identity import standardize
from .metrics import evaluate_sample

RDLogger.DisableLog("rdApp.*")

FRAGMENTER_VERSION = {"sp3": "sp3cut-v2", "sp3_legacy": "sp3cut-legacy-v1",
                      "brics": "brics-partition-v1"}
SP3_LABELS = ["aliphatic", "aromatic", "aromatic_substituent", "non_aromatic_ring",
              "non_aromatic_ring_substituent"]
SP3_LABEL_DISPLAY = {
    "aliphatic": "acyclic",
    "aromatic": "aromatic ring",
    "aromatic_substituent": "aromatic-ring substituent",
    "non_aromatic_ring": "aliphatic ring",
    "non_aromatic_ring_substituent": "aliphatic-ring substituent",
}
ERROR_CATEGORIES = ["exact", "same_fragments", "one_swap", "missing_only", "extra_only",
                    "multiple", "no_valid"]
ERROR_DISPLAY = {
    "exact": "exact match",
    "same_fragments": "same fragments, other assembly",
    "one_swap": "one fragment substituted",
    "missing_only": "fragments missing only",
    "extra_only": "extra fragments only",
    "multiple": "several fragments differ",
    "no_valid": "no valid candidate",
}


# ---------------------------------------------------------------------------
# Molecule preparation and fragmentation
# ---------------------------------------------------------------------------

def std_smiles(smiles: Optional[str]) -> Optional[str]:
    """Standardised, stereo-free canonical SMILES (None if invalid)."""
    mol = standardize(smiles)
    if mol is None:
        return None
    try:
        return Chem.MolToSmiles(mol, isomericSmiles=False)
    except Exception:
        return None


def _canon_fragment(smi: str) -> str:
    """Canonical aromatic SMILES of a fragment; Kekulé output of the engine otherwise
    depends on how the ring was entered."""
    with rdBase.BlockLogs():
        m = Chem.MolFromSmiles(smi)
    if m is None:
        return smi
    return Chem.MolToSmiles(m)


def _split_label(part: str, label: str) -> str:
    """Label of one ring of a disconnected ring fragment ('A.B')."""
    if label not in ("aromatic", "non_aromatic_ring"):
        return label
    m = Chem.MolFromSmiles(part)
    return "aromatic" if m is not None and any(a.GetIsAromatic() for a in m.GetAtoms()) \
        else "non_aromatic_ring"


def _sp3_chunk(smiles: List[str], enforce_exactly_one: bool = False) -> Dict[str, List[List[str]]]:
    """sp3-cut fragments of each SMILES.

    ``enforce_exactly_one=False`` (default here) seeds a fragment from every non-anchor
    neighbour of every anchor carbon, so every non-anchor atom is covered. The engine's
    own default (True, used for the submitted figure) skips anchors with two or more
    non-anchor neighbours (e.g. the CH2 of Ar-CH2-COOR) and thereby drops whatever is
    reachable only through them (63 of 2,507 ring-containing NIST molecules lose their
    ring, 36 of 641 halogenated molecules lose every halogen). Ring cores that the
    engine returns as one disconnected SMILES (two rings joined by a non-anchor linker,
    'A.B') are split into one fragment per ring.
    """
    from ..utils.smiles_analysis import _fragment_molecules_to_dataframe
    out: Dict[str, List[List[str]]] = {s: [] for s in smiles}
    with rdBase.BlockLogs(), contextlib.redirect_stdout(io.StringIO()):
        _, df = _fragment_molecules_to_dataframe(pd.DataFrame({"smiles": smiles}),
                                                 enforce_exactly_one=enforce_exactly_one)
    if df is not None and not df.empty:
        for parent, frag, label in zip(df.parent_smiles, df.fragment_smiles, df.fragment_label):
            if "." in frag and not enforce_exactly_one:
                for part in frag.split("."):
                    out[parent].append([_canon_fragment(part), _split_label(part, label)])
            else:
                out[parent].append([_canon_fragment(frag), label])
    return out


def _sp3_legacy_chunk(smiles: List[str]) -> Dict[str, List[List[str]]]:
    return _sp3_chunk(smiles, enforce_exactly_one=True)


def _brics_one(smi: str) -> List[List[str]]:
    from rdkit.Chem import BRICS
    import re
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return []
    try:
        broken = BRICS.BreakBRICSBonds(mol)
        frags = Chem.GetMolFrags(broken, asMols=True, sanitizeFrags=False)
    except Exception:
        return [[smi, "brics"]]
    out = []
    for f in frags:
        s = re.sub(r"\[\d+\*\]", "[*]", Chem.MolToSmiles(f))
        out.append([_canon_fragment(s), "brics"])
    return out


def _brics_chunk(smiles: List[str]) -> Dict[str, List[List[str]]]:
    return {s: _brics_one(s) for s in smiles}


_CHUNK_FN = {"sp3": _sp3_chunk, "sp3_legacy": _sp3_legacy_chunk, "brics": _brics_chunk}


class FragmentCache:
    """Standardised SMILES -> fragment multiset, persisted as JSON lines per fragmenter."""

    def __init__(self, fragmenter: str = "sp3", cache_dir: Optional[str] = None, n_jobs: int = 1):
        if fragmenter not in _CHUNK_FN:
            raise ValueError(f"unknown fragmenter {fragmenter!r}")
        self.name = fragmenter
        self.n_jobs = max(1, n_jobs)
        self.path = (os.path.join(cache_dir, f"fragments_{FRAGMENTER_VERSION[fragmenter]}.jsonl")
                     if cache_dir else None)
        self._map: Dict[str, Counter] = {}
        if self.path and os.path.exists(self.path):
            with open(self.path) as f:
                for line in f:
                    s, frags = json.loads(line)
                    self._map[s] = Counter(tuple(x) for x in frags)

    def __contains__(self, smi):
        return smi in self._map

    def get(self, std: Optional[str]) -> Optional[Counter]:
        return None if std is None else self._map.get(std)

    def add(self, std_list: Iterable[Optional[str]], chunk: int = 2000) -> None:
        todo = sorted({s for s in std_list if s is not None and s not in self._map})
        if not todo:
            return
        chunks = [todo[i:i + chunk] for i in range(0, len(todo), chunk)]
        fn = _CHUNK_FN[self.name]
        if self.n_jobs > 1 and len(chunks) > 1:
            with ProcessPoolExecutor(self.n_jobs) as ex:
                results = list(ex.map(fn, chunks))
        else:
            results = [fn(c) for c in chunks]
        new = {}
        for r in results:
            new.update(r)
        for s, frags in new.items():
            self._map[s] = Counter(tuple(x) for x in frags)
        if self.path:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "a") as f:
                for s, frags in new.items():
                    f.write(json.dumps([s, frags]) + "\n")


# ---------------------------------------------------------------------------
# Predictions -> per-sample fragment records
# ---------------------------------------------------------------------------

@dataclass
class RunFragments:
    """Fragment multisets of the targets and the first ``k`` candidates of one run."""
    name: str
    targets: List[str]
    target_std: List[Optional[str]]
    exact: np.ndarray                          # [N] top-1 identity hit
    hit_rank: List[Optional[int]]
    cand_std: List[List[str]]                  # [N][<=k] standardised candidates
    target_frags: List[Counter] = field(default_factory=list)
    cand_frags: List[List[Counter]] = field(default_factory=list)


def load_predictions(path: str) -> pd.DataFrame:
    if os.path.isdir(path):
        path = os.path.join(path, "test_predictions.parquet")
    df = pd.read_parquet(path)
    return df.sort_values("index").reset_index(drop=True) if "index" in df else df


def run_fragments(pred: pd.DataFrame, cache: FragmentCache, name: str = "", k: int = 10,
                  beams: int = 50) -> RunFragments:
    targets = pred["target"].tolist()
    t_std, cands, exact, ranks = [], [], [], []
    for tgt, bs in zip(targets, pred["preds"]):
        ev = evaluate_sample(tgt, list(bs)[:beams])
        r = ev.hit_rank()
        ranks.append(r)
        exact.append(r == 1)
        t_std.append(std_smiles(tgt))
        cands.append([s for s in (std_smiles(c) for c in ev.unique_smiles[:k]) if s is not None])
    cache.add(t_std + [c for cs in cands for c in cs])
    rf = RunFragments(name, targets, t_std, np.array(exact), ranks, cands)
    rf.target_frags = [cache.get(s) or Counter() for s in t_std]
    rf.cand_frags = [[cache.get(c) or Counter() for c in cs] for cs in cands]
    return rf


def _overlap(a: Counter, b: Counter) -> int:
    return sum((a & b).values())


def _prf(t: Counter, p: Optional[Counter]):
    nt = sum(t.values())
    if p is None:
        return 0.0, np.nan, 0.0, nt, 0, 0
    n_p = sum(p.values())
    sh = _overlap(t, p)
    rec = sh / nt if nt else np.nan
    prec = sh / n_p if n_p else np.nan
    f1 = 2 * sh / (nt + n_p) if (nt + n_p) else np.nan
    return rec, prec, f1, nt, n_p, sh


def error_category(exact: bool, t: Counter, p: Optional[Counter]) -> str:
    if exact:
        return "exact"
    if p is None:
        return "no_valid"
    miss, extra = t - p, p - t
    nm, ne = sum(miss.values()), sum(extra.values())
    if nm == 0 and ne == 0:
        return "same_fragments"
    if nm == 1 and ne == 1:
        return "one_swap"
    if ne == 0:
        return "missing_only"
    if nm == 0:
        return "extra_only"
    return "multiple"


def _elements(smi: Optional[str]) -> Optional[Counter]:
    if smi is None:
        return None
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    c = Counter()
    for a in m.GetAtoms():
        c[a.GetSymbol()] += 1
        c["H"] += a.GetTotalNumHs()
    return c


def formula_relation(target: Optional[str], pred: Optional[str]) -> str:
    """'isomer' (same formula), 'homolog' (differs by (CH2)n only), 'other', or ''."""
    a, b = _elements(target), _elements(pred)
    if a is None or b is None:
        return ""
    d = {k: b.get(k, 0) - a.get(k, 0) for k in set(a) | set(b)}
    if all(v == 0 for v in d.values()):
        return "isomer"
    if all(v == 0 for k, v in d.items() if k not in ("C", "H")) and d.get("C", 0) != 0 \
            and d.get("H", 0) == 2 * d.get("C", 0):
        return "homolog"
    return "other"


def sample_table(rf: RunFragments, oracle_ks: Sequence[int] = (1, 3, 5, 10)) -> pd.DataFrame:
    """One row per test spectrum: top-1 fragment recall/precision/F1, error category,
    formula relation of the top-1 candidate to the target, oracle@k fragment recall
    (upper bound)."""
    rows = []
    for i, t in enumerate(rf.target_frags):
        cf = rf.cand_frags[i]
        p1 = cf[0] if cf else None
        rec, prec, f1, nt, n_p, sh = _prf(t, p1)
        top1 = rf.cand_std[i][0] if rf.cand_std[i] else None
        r = {"i": i, "target": rf.targets[i], "top1": top1,
             "exact": bool(rf.exact[i]), "hit_rank": rf.hit_rank[i],
             "n_target_frags": nt, "n_pred_frags": n_p, "n_shared": sh,
             "recall": rec, "precision": prec, "f1": f1,
             "frag_count_delta": (n_p - nt) if p1 is not None else np.nan,
             "category": error_category(bool(rf.exact[i]), t, p1),
             "formula_relation": "" if rf.exact[i] else formula_relation(rf.target_std[i], top1)}
        for k in oracle_ks:
            best = max((_prf(t, c)[0] for c in cf[:k]), default=0.0)
            r[f"oracle{k}_recall"] = best
        rows.append(r)
    return pd.DataFrame(rows)


def swap_pairs(rf: RunFragments) -> Counter:
    """(missed fragment, substituted fragment) for top-1 predictions that differ from the
    target by exactly one fragment instance each way."""
    out: Counter = Counter()
    for i, t in enumerate(rf.target_frags):
        if rf.exact[i] or not rf.cand_frags[i]:
            continue
        p = rf.cand_frags[i][0]
        miss, extra = t - p, p - t
        if sum(miss.values()) == 1 and sum(extra.values()) == 1:
            out[(next(iter(miss)), next(iter(extra)))] += 1
    return out


# ---------------------------------------------------------------------------
# Per-fragment statistics, pooled over seeds, with molecule bootstrap
# ---------------------------------------------------------------------------

@dataclass
class FragmentMatrices:
    """Count matrices over F fragment types × N test molecules (summed over S seeds)."""
    keys: List[tuple]
    n_seeds: int
    target: np.ndarray        # [F, N] target instances (identical for every seed)
    hit1: np.ndarray          # [F, N] recovered by top-1, summed over seeds
    hitk: np.ndarray          # [F, N] recovered by some candidate among the first k
    pred1: np.ndarray         # [F, N] instances in the top-1 candidate, summed over seeds
    k: int


def fragment_matrices(runs: Sequence[RunFragments], k: int = 10,
                      keys: Optional[List[tuple]] = None) -> FragmentMatrices:
    """Stack seeds of one model. All runs must share the same test targets in order."""
    base = runs[0]
    for r in runs[1:]:
        if r.target_std != base.target_std:
            raise ValueError(f"runs {base.name} and {r.name} have different test targets")
    if keys is None:
        ks = set()
        for c in base.target_frags:
            ks.update(c)
        for r in runs:
            for cf in r.cand_frags:
                if cf:
                    ks.update(cf[0])
        keys = sorted(ks)
    idx = {kk: j for j, kk in enumerate(keys)}
    F, N = len(keys), len(base.targets)
    tgt = np.zeros((F, N), np.int32)
    for i, c in enumerate(base.target_frags):
        for kk, v in c.items():
            tgt[idx[kk], i] = v
    hit1 = np.zeros_like(tgt); hitk = np.zeros_like(tgt); pred1 = np.zeros_like(tgt)
    for r in runs:
        for i, cf in enumerate(r.cand_frags):
            if not cf:
                continue
            for kk, v in cf[0].items():
                if kk in idx:
                    j = idx[kk]
                    pred1[j, i] += v
                    hit1[j, i] += min(v, tgt[j, i])
            for kk, v in base.target_frags[i].items():
                best = max((c.get(kk, 0) for c in cf[:k]), default=0)
                hitk[idx[kk], i] += min(v, best)
    return FragmentMatrices(keys, len(runs), tgt, hit1, hitk, pred1, k)


def bootstrap_weights(n: int, n_boot: int = 2000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).T.astype(np.float64)  # [N, B]


def _ratio_ci(num: np.ndarray, den: np.ndarray, W: np.ndarray, alpha=0.05):
    """Point ratio sum(num)/sum(den) per row and percentile CI under molecule weights W."""
    import warnings
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # rows with no support -> NaN
        point = num.sum(1) / den.sum(1)
        boot = (num @ W) / (den @ W)
        lo = np.nanpercentile(boot, 100 * alpha / 2, axis=1)
        hi = np.nanpercentile(boot, 100 * (1 - alpha / 2), axis=1)
    return point, lo, hi, boot


def wilson(p, n, z=1.96):
    p, n = np.asarray(p, float), np.asarray(n, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = 1 + z ** 2 / n
        c = (p + z ** 2 / (2 * n)) / d
        h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return c - h, c + h


def fragment_table(M: FragmentMatrices, W: np.ndarray,
                   train_counts: Optional[Dict[str, Counter]] = None) -> pd.DataFrame:
    """One row per fragment type: test support, top-1 recall / precision with molecule
    bootstrap CIs, oracle@k recall, training support."""
    S = M.n_seeds
    tgtS = M.target * S
    rec, rlo, rhi, _ = _ratio_ci(M.hit1, tgtS, W)
    reck, _, _, _ = _ratio_ci(M.hitk, tgtS, W)
    prec, plo, phi, _ = _ratio_ci(M.hit1, M.pred1, W)
    df = pd.DataFrame({
        "fragment": [k[0] for k in M.keys], "label": [k[1] for k in M.keys],
        "n_test_mol": (M.target > 0).sum(1), "n_test_inst": M.target.sum(1),
        "n_pred_inst_per_seed": M.pred1.sum(1) / S,
        "recall_top1": rec, "recall_top1_lo": rlo, "recall_top1_hi": rhi,
        f"recall_oracle{M.k}": reck,
        "precision_top1": prec, "precision_top1_lo": plo, "precision_top1_hi": phi,
    })
    df["miss_rate_top1"] = 1 - df["recall_top1"]
    if train_counts:
        for name, cnt in train_counts.items():
            df[f"n_{name}_mol"] = [cnt.get(k, 0) for k in M.keys]
    return df


def label_table(M: FragmentMatrices, W: np.ndarray, label_of=None) -> pd.DataFrame:
    """Micro recall / precision / F1 per fragment class (label_of maps key -> list of
    classes; default is the fragmenter label)."""
    label_of = label_of or (lambda k: [k[1]])
    groups: Dict[str, List[int]] = {}
    for j, k in enumerate(M.keys):
        for c in label_of(k):
            groups.setdefault(c, []).append(j)
    S = M.n_seeds
    rows = []
    for c, js in groups.items():
        t = (M.target[js] * S).sum(0, keepdims=True)
        h = M.hit1[js].sum(0, keepdims=True)
        p = M.pred1[js].sum(0, keepdims=True)
        r, rlo, rhi, rb = _ratio_ci(h, t, W)
        pr, plo, phi, pb = _ratio_ci(h, p, W)
        with np.errstate(invalid="ignore", divide="ignore"):
            f1b = 2 * rb * pb / (rb + pb)
            f1 = 2 * r * pr / (r + pr)
        rows.append({"class": c, "n_test_inst": int(M.target[js].sum()),
                     "n_test_mol": int((M.target[js].sum(0) > 0).sum()),
                     "recall": r[0], "recall_lo": rlo[0], "recall_hi": rhi[0],
                     "precision": pr[0], "precision_lo": plo[0], "precision_hi": phi[0],
                     "f1": f1[0], "f1_lo": np.nanpercentile(f1b, 2.5),
                     "f1_hi": np.nanpercentile(f1b, 97.5)})
    return pd.DataFrame(rows).sort_values("n_test_inst", ascending=False).reset_index(drop=True)


def overall_summary(M: FragmentMatrices, samples: Sequence[pd.DataFrame], W: np.ndarray) -> dict:
    """Micro (instance-pooled) recall / precision / F1 at top-1 and oracle@k, plus
    per-sample means and the per-seed spread."""
    S = M.n_seeds
    t = (M.target.sum(0) * S)[None]
    h = M.hit1.sum(0)[None]
    p = M.pred1.sum(0)[None]
    hk = M.hitk.sum(0)[None]
    r, rlo, rhi, rb = _ratio_ci(h, t, W)
    pr, plo, phi, pb = _ratio_ci(h, p, W)
    rk, rklo, rkhi, _ = _ratio_ci(hk, t, W)
    f1b = 2 * rb * pb / (rb + pb)
    out = {
        "n_test_mol": int(M.target.shape[1]), "n_seeds": S,
        "n_fragment_types_test": int((M.target.sum(1) > 0).sum()),
        "micro_recall_top1": [r[0], rlo[0], rhi[0]],
        "micro_precision_top1": [pr[0], plo[0], phi[0]],
        "micro_f1_top1": [2 * r[0] * pr[0] / (r[0] + pr[0]), np.nanpercentile(f1b, 2.5),
                          np.nanpercentile(f1b, 97.5)],
        f"micro_recall_oracle{M.k}": [rk[0], rklo[0], rkhi[0]],
    }
    per_seed = []
    for s in samples:
        wrong = s[~s.exact]
        cats = s.category.value_counts(normalize=True).reindex(ERROR_CATEGORIES, fill_value=0)
        per_seed.append({
            "exact_top1": s.exact.mean(),
            "mean_recall_top1": s.recall.mean(),
            "mean_precision_top1": s.precision.mean(),
            "mean_f1_top1": s.f1.fillna(0).mean(),
            "mean_recall_top1_incorrect": wrong.recall.mean(),
            "frac_incorrect_with_recall_ge_0.5": (wrong.recall >= 0.5).mean(),
            "frac_incorrect_all_fragments_recovered": (wrong.recall == 1).mean(),
            **{f"oracle{k}_mean_recall": s[f"oracle{k}_recall"].mean()
               for k in (1, 3, 5, 10) if f"oracle{k}_recall" in s},
            **{f"cat_{c}": float(v) for c, v in cats.items()},
        })
    ps = pd.DataFrame(per_seed)
    out["per_seed"] = ps.to_dict("list")
    out["seed_mean"] = ps.mean().to_dict()
    out["seed_sd"] = (ps.std(ddof=1) if len(ps) > 1 else ps.mean() * np.nan).to_dict()
    return out


def compare_fragments(MA: FragmentMatrices, MB: FragmentMatrices, W: np.ndarray,
                      min_mol: int = 5) -> pd.DataFrame:
    """Per-fragment top-1 recall of model B minus model A on the same test molecules
    (paired molecule bootstrap)."""
    keys = sorted(set(k for k, n in zip(MA.keys, MA.target.sum(1)) if n > 0))
    ia = {k: j for j, k in enumerate(MA.keys)}
    ib = {k: j for j, k in enumerate(MB.keys)}
    rows = []
    ja = [ia[k] for k in keys]
    jb = [ib.get(k) for k in keys]
    tA = MA.target[ja] * MA.n_seeds
    hA = MA.hit1[ja]
    tB = MA.target[ja] * MB.n_seeds
    hB = np.stack([MB.hit1[j] if j is not None else np.zeros(MA.target.shape[1]) for j in jb])
    rA, _, _, bA = _ratio_ci(hA, tA, W)
    rB, _, _, bB = _ratio_ci(hB, tB, W)
    d = bB - bA
    for n, k in enumerate(keys):
        nm = int((MA.target[ja[n]] > 0).sum())
        if nm < min_mol:
            continue
        rows.append({"fragment": k[0], "label": k[1], "n_test_mol": nm,
                     "n_test_inst": int(MA.target[ja[n]].sum()),
                     "recall_A": rA[n], "recall_B": rB[n], "delta": rB[n] - rA[n],
                     "delta_lo": np.nanpercentile(d[n], 2.5),
                     "delta_hi": np.nanpercentile(d[n], 97.5)})
    out = pd.DataFrame(rows)
    # overall micro difference
    return out.sort_values("n_test_inst", ascending=False).reset_index(drop=True)


def overall_delta(MA: FragmentMatrices, MB: FragmentMatrices, W: np.ndarray) -> dict:
    tA = (MA.target.sum(0) * MA.n_seeds)[None]
    tB = (MB.target.sum(0) * MB.n_seeds)[None]
    _, _, _, bA = _ratio_ci(MA.hit1.sum(0)[None], tA, W)
    _, _, _, bB = _ratio_ci(MB.hit1.sum(0)[None], tB, W)
    rA = MA.hit1.sum() / tA.sum()
    rB = MB.hit1.sum() / tB.sum()
    d = (bB - bA)[0]
    return {"micro_recall_A": rA, "micro_recall_B": rB, "delta": rB - rA,
            "delta_ci": [np.percentile(d, 2.5), np.percentile(d, 97.5)]}


# ---------------------------------------------------------------------------
# Training-set support and the frequency model
# ---------------------------------------------------------------------------

def training_support(smiles: Sequence[str], cache: FragmentCache) -> Counter:
    """Number of training molecules containing each fragment type."""
    std = sorted({s for s in (std_smiles(x) for x in smiles) if s is not None})
    cache.add(std)
    cnt: Counter = Counter()
    for s in std:
        c = cache.get(s)
        if c:
            cnt.update(set(c))
    return cnt


def fit_frequency_model(ft: pd.DataFrame, x_col: str, n_seeds: int, min_mol: int = 1):
    """Binomial logistic regression of fragment-instance recovery (top-1) on
    log10(1 + training support); returns (a, b) and adds expected recall, a Wilson
    interval on the observed recall (n = test instances) and an outlier flag."""
    d = ft[ft.n_test_mol >= min_mol]
    x = np.log10(1 + d[x_col].to_numpy(float))
    n = d.n_test_inst.to_numpy(float) * n_seeds
    y = d.recall_top1.to_numpy(float) * n
    beta = np.zeros(2)
    X = np.stack([np.ones_like(x), x], 1)
    for _ in range(50):                                   # IRLS
        p = 1 / (1 + np.exp(-X @ beta))
        w = n * p * (1 - p) + 1e-9
        z = X @ beta + (y - n * p) / w
        beta_new = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * z))
        if np.max(np.abs(beta_new - beta)) < 1e-8:
            beta = beta_new
            break
        beta = beta_new
    xa = np.log10(1 + ft[x_col].to_numpy(float))
    ft = ft.copy()
    ft["expected_recall"] = 1 / (1 + np.exp(-(beta[0] + beta[1] * xa)))
    lo, hi = wilson(ft.recall_top1, ft.n_test_inst)
    ft["recall_wilson_lo"], ft["recall_wilson_hi"] = lo, hi
    ft["flag"] = np.where(hi < ft.expected_recall, "harder",
                          np.where(lo > ft.expected_recall, "easier", ""))
    ft.attrs["trend"] = (float(beta[0]), float(beta[1]))
    return beta, ft
