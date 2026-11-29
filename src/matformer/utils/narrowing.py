"""
Narrowing power metric for beam-search predictions.

Measures how effectively a set of beam predictions restricts chemical space
relative to a naive heavy-atom-count baseline.  Given a reference library
(e.g. a PubChem sample), the narrowing power for a single test sample is::

    NP = 1 - |intersection| / |HA-matched|

where:
- *HA-matched* = reference compounds whose heavy-atom count falls within the
  range spanned by valid beam predictions (± a margin).
- *intersection* = subset of HA-matched compounds that lie within the
  Tanimoto neighbourhood (Morgan FP, threshold τ) of **every** valid beam
  prediction.

A value near 1.0 means the beam set almost completely pins down the target
within the HA-matched pool; near 0.0 means the beams are so diverse /
uninformative that most of the pool survives.

Two storage backends are supported:

- **In-memory** (``ReferenceLibrary``): holds RDKit ExplicitBitVect objects.
  Fast for training-corpus-sized references (up to ~1M compounds).
- **Sharded on-disk** (``ShardedReferenceLibrary``): stores packed-bit numpy
  arrays partitioned by heavy-atom count.  Designed for PubChem-scale
  references (~100M compounds) where only the relevant HA shards are
  memory-mapped at query time.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs

RDLogger.logger().setLevel(RDLogger.CRITICAL)


# ---------------------------------------------------------------------------
# Vectorised packed-bit Tanimoto
# ---------------------------------------------------------------------------

# Precompute popcount table for bytes 0–255
_POPCOUNT_TABLE = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)


def _bulk_tanimoto_packed(
    query: np.ndarray,
    ref_packed: np.ndarray,
    query_popcount: int,
    ref_popcounts: np.ndarray,
) -> np.ndarray:
    """Vectorised Tanimoto between one query and many references.

    All fingerprints are in packed-bit form: uint8 arrays where each byte
    encodes 8 bits via ``np.packbits``.

    Parameters
    ----------
    query : np.ndarray, shape [n_bytes], dtype uint8
    ref_packed : np.ndarray, shape [N, n_bytes], dtype uint8
    query_popcount : int
    ref_popcounts : np.ndarray, shape [N], dtype int32

    Returns
    -------
    np.ndarray, shape [N], dtype float32
        Tanimoto similarities.
    """
    # Intersection popcount via bitwise AND + lookup table
    intersection_bytes = np.bitwise_and(ref_packed, query[np.newaxis, :])
    intersection_counts = _POPCOUNT_TABLE[intersection_bytes].sum(axis=1)

    union_counts = query_popcount + ref_popcounts - intersection_counts
    # Guard division by zero (both fingerprints empty → similarity = 0)
    sims = np.where(
        union_counts > 0,
        intersection_counts.astype(np.float32) / union_counts.astype(np.float32),
        0.0,
    )
    return sims


def _fp_to_packed(fp: DataStructs.ExplicitBitVect) -> tuple[np.ndarray, int]:
    """Convert an RDKit ExplicitBitVect to a packed uint8 array."""
    n_bits = fp.GetNumBits()
    arr = np.zeros(n_bits, dtype=np.uint8)
    for bit in fp.GetOnBits():
        arr[bit] = 1
    packed = np.packbits(arr)
    return packed, int(fp.GetNumOnBits())


# ---------------------------------------------------------------------------
# In-memory reference library (training-corpus scale)
# ---------------------------------------------------------------------------

class ReferenceLibrary:
    """Precomputed Morgan fingerprints + heavy-atom counts for a compound set.

    Suitable for up to ~1M compounds.  For PubChem scale, use
    :class:`ShardedReferenceLibrary`.

    Parameters
    ----------
    fps : list[DataStructs.ExplicitBitVect]
        Morgan fingerprints (radius 2, 2048 bits by default).
    ha_counts : np.ndarray, shape [N]
        Heavy-atom count for each compound.
    """

    def __init__(
        self,
        fps: list[DataStructs.ExplicitBitVect],
        ha_counts: np.ndarray,
    ):
        self.fps = fps
        self.ha_counts = ha_counts

    def __len__(self) -> int:
        return len(self.fps)

    # ---- Construction helpers ------------------------------------------------

    @classmethod
    def from_smiles_list(
        cls,
        smiles_list: list[str],
        radius: int = 2,
        n_bits: int = 2048,
    ) -> "ReferenceLibrary":
        """Build a library from an in-memory list of SMILES.

        Invalid SMILES are silently skipped. Duplicates are kept (they
        reflect the natural frequency in the dataset, which is desirable
        for a representative reference).
        """
        fps: list[DataStructs.ExplicitBitVect] = []
        ha: list[int] = []
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits))
            ha.append(mol.GetNumHeavyAtoms())
        return cls(fps, np.array(ha, dtype=np.int32))

    @classmethod
    def from_smiles_file(
        cls,
        path: str | Path,
        smiles_col: int = 0,
        delimiter: str = "\t",
        max_compounds: Optional[int] = None,
        radius: int = 2,
        n_bits: int = 2048,
    ) -> "ReferenceLibrary":
        """Build a library from a text file with one SMILES per line."""
        fps: list[DataStructs.ExplicitBitVect] = []
        ha: list[int] = []

        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split(delimiter)
                if smiles_col >= len(parts):
                    continue
                smi = parts[smiles_col].strip()
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    continue
                fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits))
                ha.append(mol.GetNumHeavyAtoms())
                if max_compounds is not None and len(fps) >= max_compounds:
                    break

        return cls(fps, np.array(ha, dtype=np.int32))

    @classmethod
    def from_npz(cls, path: str | Path) -> "ReferenceLibrary":
        """Load a library saved with :meth:`save_npz`."""
        data = np.load(path)
        ha_counts = data["ha_counts"]
        fp_array = data["fp_array"]   # [N, n_bits] uint8
        n_bits = fp_array.shape[1]

        fps: list[DataStructs.ExplicitBitVect] = []
        for row in fp_array:
            bv = DataStructs.ExplicitBitVect(n_bits)
            on_bits = np.where(row)[0].tolist()
            bv.SetBitsFromList(on_bits)
            fps.append(bv)

        return cls(fps, ha_counts)

    def save_npz(self, path: str | Path) -> None:
        """Save to a compact ``.npz`` file for fast reloading."""
        n_bits = self.fps[0].GetNumBits() if self.fps else 2048
        fp_array = np.zeros((len(self.fps), n_bits), dtype=np.uint8)
        for i, bv in enumerate(self.fps):
            for bit in bv.GetOnBits():
                fp_array[i, bit] = 1
        np.savez_compressed(path, fp_array=fp_array, ha_counts=self.ha_counts)

    # ---- Querying ------------------------------------------------------------

    def ha_range_mask(self, ha_lo: int, ha_hi: int) -> np.ndarray:
        """Return a boolean mask for compounds with ``ha_lo <= HA <= ha_hi``."""
        return (self.ha_counts >= ha_lo) & (self.ha_counts <= ha_hi)


# ---------------------------------------------------------------------------
# Sharded on-disk reference library (PubChem scale)
# ---------------------------------------------------------------------------

class ShardedReferenceLibrary:
    """Heavy-atom-count-sharded reference library for large compound sets.

    Directory layout::

        ref_dir/
            meta.npz          # {n_bits: int, ha_min: int, ha_max: int}
            ha_01.npz         # {fp_packed: [N, n_bytes] uint8, popcounts: [N] int32}
            ha_02.npz
            ...
            ha_70.npz

    Each shard contains all compounds with that exact heavy-atom count.
    Shards are loaded (and optionally memory-mapped) on demand.

    Parameters
    ----------
    ref_dir : str or Path
        Directory containing the shard files.
    """

    def __init__(self, ref_dir: str | Path):
        self.ref_dir = Path(ref_dir)
        meta = np.load(self.ref_dir / "meta.npz")
        self.n_bits: int = int(meta["n_bits"])
        self.n_bytes: int = int(np.ceil(self.n_bits / 8))
        self.ha_min: int = int(meta["ha_min"])
        self.ha_max: int = int(meta["ha_max"])
        self._total: int = int(meta["total"])
        self._cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def __len__(self) -> int:
        return self._total

    def _shard_path(self, ha: int) -> Path:
        return self.ref_dir / f"ha_{ha:02d}.npz"

    def get_shard(self, ha: int) -> tuple[np.ndarray, np.ndarray] | None:
        """Load (fp_packed, popcounts) for a single HA value, with caching."""
        if ha in self._cache:
            return self._cache[ha]

        path = self._shard_path(ha)
        if not path.exists():
            return None

        data = np.load(path)
        fp_packed = data["fp_packed"]     # [N_ha, n_bytes] uint8
        popcounts = data["popcounts"]     # [N_ha] int32
        self._cache[ha] = (fp_packed, popcounts)
        return fp_packed, popcounts

    def get_ha_range(
        self, ha_lo: int, ha_hi: int,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Concatenate shards for a range of HA values.

        Returns (fp_packed, popcounts, pool_size).
        """
        parts_fp = []
        parts_pc = []
        for ha in range(max(ha_lo, self.ha_min), min(ha_hi, self.ha_max) + 1):
            shard = self.get_shard(ha)
            if shard is None:
                continue
            parts_fp.append(shard[0])
            parts_pc.append(shard[1])

        if not parts_fp:
            empty_fp = np.empty((0, self.n_bytes), dtype=np.uint8)
            empty_pc = np.empty(0, dtype=np.int32)
            return empty_fp, empty_pc, 0

        fp_packed = np.concatenate(parts_fp, axis=0)
        popcounts = np.concatenate(parts_pc, axis=0)
        return fp_packed, popcounts, len(popcounts)

    # ---- Building shards -----------------------------------------------------

    @staticmethod
    def build_from_smiles_iter(
        smiles_iter,
        output_dir: str | Path,
        max_mw: float = 1000.0,
        max_ha: int = 70,
        radius: int = 2,
        n_bits: int = 2048,
        report_every: int = 1_000_000,
    ) -> "ShardedReferenceLibrary":
        """Build sharded library from an iterable of SMILES strings.

        Parameters
        ----------
        smiles_iter : iterable of str
            SMILES strings (invalid ones are skipped).
        output_dir : str or Path
            Directory to write shard files into (created if needed).
        max_mw : float
            Maximum molecular weight.
        max_ha : int
            Maximum heavy atom count.
        radius, n_bits : int
            Morgan fingerprint parameters.
        report_every : int
            Print progress every N SMILES.
        """
        from collections import defaultdict
        from rdkit.Chem import Descriptors as Desc

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        organic_atoms = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53}
        n_bytes = int(np.ceil(n_bits / 8))

        # Accumulate per-HA shard data
        shards: dict[int, tuple[list, list]] = defaultdict(lambda: ([], []))
        n_read = 0
        n_kept = 0

        for smi in smiles_iter:
            n_read += 1
            if n_read % report_every == 0:
                print(f"\r  Processed {n_read / 1e6:.1f}M, kept {n_kept / 1e6:.2f}M",
                      end="", flush=True)

            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue

            n_ha = mol.GetNumHeavyAtoms()
            if n_ha == 0 or n_ha > max_ha:
                continue

            atom_nums = {a.GetAtomicNum() for a in mol.GetAtoms()}
            if not atom_nums.issubset(organic_atoms):
                continue

            if Desc.ExactMolWt(mol) > max_mw:
                continue

            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
            packed, popcount = _fp_to_packed(fp)

            fp_list, pc_list = shards[n_ha]
            fp_list.append(packed)
            pc_list.append(popcount)
            n_kept += 1

        print(f"\n  Total: read {n_read}, kept {n_kept}")

        # Write shards
        ha_values = sorted(shards.keys())
        for ha in ha_values:
            fp_list, pc_list = shards[ha]
            fp_packed = np.array(fp_list, dtype=np.uint8)
            popcounts = np.array(pc_list, dtype=np.int32)
            np.savez_compressed(
                output_dir / f"ha_{ha:02d}.npz",
                fp_packed=fp_packed,
                popcounts=popcounts,
            )
            print(f"  Shard ha={ha:2d}: {len(pc_list):>8,} compounds")

        np.savez(
            output_dir / "meta.npz",
            n_bits=n_bits,
            ha_min=min(ha_values),
            ha_max=max(ha_values),
            total=n_kept,
        )

        print(f"  Wrote {len(ha_values)} shards to {output_dir}")
        return ShardedReferenceLibrary(output_dir)


# ---------------------------------------------------------------------------
# Per-sample narrowing power
# ---------------------------------------------------------------------------

def _narrowing_result(np_value, ha_pool_size, intersection_size, n_valid_beams):
    return {
        "narrowing_power": np_value,
        "ha_pool_size": ha_pool_size,
        "intersection_size": intersection_size,
        "n_valid_beams": n_valid_beams,
    }


_NAN_RESULT = lambda n=0: _narrowing_result(float("nan"), 0, 0, n)


def narrowing_power_single(
    pred_smiles: list[str],
    ref: ReferenceLibrary | ShardedReferenceLibrary,
    ha_margin: int = 2,
    tanimoto_threshold: float = 0.3,
    radius: int = 2,
    n_bits: int = 2048,
) -> dict:
    """Compute narrowing power for one test sample.

    Works with both :class:`ReferenceLibrary` (in-memory) and
    :class:`ShardedReferenceLibrary` (on-disk).

    Parameters
    ----------
    pred_smiles : list[str]
        Beam predictions (all beams for one sample).
    ref : ReferenceLibrary or ShardedReferenceLibrary
        Precomputed reference compound set.
    ha_margin : int
        Heavy-atom count tolerance (±) around the beam prediction range.
    tanimoto_threshold : float
        Tanimoto similarity threshold defining a "neighbourhood".
    radius, n_bits : int
        Morgan FP parameters (must match the reference library).

    Returns
    -------
    dict with keys:
        ``"narrowing_power"`` : float (0–1, or NaN if no HA-matched refs)
        ``"ha_pool_size"``    : int   (number of HA-matched reference compounds)
        ``"intersection_size"``: int  (compounds in all beam neighbourhoods)
        ``"n_valid_beams"``   : int
    """
    # Build fingerprints for valid beam predictions
    beam_fps: list[DataStructs.ExplicitBitVect] = []
    beam_ha: list[int] = []
    for smi in pred_smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        beam_fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits))
        beam_ha.append(mol.GetNumHeavyAtoms())

    if not beam_fps:
        return _NAN_RESULT()

    ha_lo = min(beam_ha) - ha_margin
    ha_hi = max(beam_ha) + ha_margin

    # --- Dispatch to the appropriate backend ---
    if isinstance(ref, ShardedReferenceLibrary):
        return _narrowing_sharded(beam_fps, ref, ha_lo, ha_hi, tanimoto_threshold)
    else:
        return _narrowing_inmemory(beam_fps, ref, ha_lo, ha_hi, tanimoto_threshold)


def _narrowing_inmemory(
    beam_fps: list[DataStructs.ExplicitBitVect],
    ref: ReferenceLibrary,
    ha_lo: int,
    ha_hi: int,
    tanimoto_threshold: float,
) -> dict:
    """In-memory path using RDKit BulkTanimotoSimilarity."""
    ha_mask = ref.ha_range_mask(ha_lo, ha_hi)
    ha_indices = np.where(ha_mask)[0]
    ha_pool_size = len(ha_indices)

    if ha_pool_size == 0:
        return _NAN_RESULT(len(beam_fps))

    in_intersection = np.ones(ha_pool_size, dtype=bool)

    for bfp in beam_fps:
        ref_subset = [ref.fps[j] for j in ha_indices]
        sims = DataStructs.BulkTanimotoSimilarity(bfp, ref_subset)
        in_intersection &= np.array(sims) >= tanimoto_threshold

    intersection_size = int(in_intersection.sum())
    return _narrowing_result(
        1.0 - intersection_size / ha_pool_size,
        ha_pool_size, intersection_size, len(beam_fps),
    )


def _narrowing_sharded(
    beam_fps: list[DataStructs.ExplicitBitVect],
    ref: ShardedReferenceLibrary,
    ha_lo: int,
    ha_hi: int,
    tanimoto_threshold: float,
) -> dict:
    """Sharded path using vectorised packed-bit Tanimoto."""
    fp_packed, ref_popcounts, pool_size = ref.get_ha_range(ha_lo, ha_hi)

    if pool_size == 0:
        return _NAN_RESULT(len(beam_fps))

    in_intersection = np.ones(pool_size, dtype=bool)

    for bfp in beam_fps:
        q_packed, q_popcount = _fp_to_packed(bfp)
        sims = _bulk_tanimoto_packed(q_packed, fp_packed, q_popcount, ref_popcounts)
        in_intersection &= sims >= tanimoto_threshold

    intersection_size = int(in_intersection.sum())
    return _narrowing_result(
        1.0 - intersection_size / pool_size,
        pool_size, intersection_size, len(beam_fps),
    )


# ---------------------------------------------------------------------------
# Batch analysis
# ---------------------------------------------------------------------------

def narrowing_power_batch(
    results: list[dict],
    ref: ReferenceLibrary | ShardedReferenceLibrary,
    ha_margin: int = 2,
    tanimoto_threshold: float = 0.3,
    radius: int = 2,
    n_bits: int = 2048,
) -> dict:
    """Compute narrowing power across all test samples.

    Parameters
    ----------
    results : list of dict
        Each dict has ``"preds"`` (list[str]).
    ref : ReferenceLibrary or ShardedReferenceLibrary
        Precomputed reference compound set.
    ha_margin, tanimoto_threshold, radius, n_bits :
        Passed to :func:`narrowing_power_single`.

    Returns
    -------
    dict with keys:
        ``"per_sample"``       : list[dict]  (per-sample results)
        ``"mean"``             : float
        ``"median"``           : float
        ``"std"``              : float
        ``"mean_pool_size"``   : float
        ``"mean_intersection"``: float
    """
    per_sample = []
    for entry in results:
        r = narrowing_power_single(
            entry["preds"], ref,
            ha_margin=ha_margin,
            tanimoto_threshold=tanimoto_threshold,
            radius=radius,
            n_bits=n_bits,
        )
        per_sample.append(r)

    nps = np.array([r["narrowing_power"] for r in per_sample])
    valid = nps[~np.isnan(nps)]

    return {
        "per_sample": per_sample,
        "mean": float(np.mean(valid)) if len(valid) > 0 else float("nan"),
        "median": float(np.median(valid)) if len(valid) > 0 else float("nan"),
        "std": float(np.std(valid)) if len(valid) > 0 else float("nan"),
        "mean_pool_size": float(np.mean([r["ha_pool_size"] for r in per_sample])),
        "mean_intersection": float(np.mean([r["intersection_size"] for r in per_sample])),
    }
