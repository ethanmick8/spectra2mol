#--------------------------------
# Import: Basic Python Libraries
#--------------------------------
import gc
import hashlib
import os
import torch
import numpy as np
from pytorch_lightning import LightningDataModule
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import pandas as pd
import pyarrow.parquet as pq
import json
from hydra.utils import instantiate
from typing import List, Any, Optional, Callable
from omegaconf import DictConfig
from rdkit import Chem, DataStructs
from rdkit import RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from ..utils.augmentations import (horizontal_shift_augment, smiles_augment, compute_targeted_aug_counts,
                                   spectral_view, SHIFT_VIEW)
from ..utils.tokenization import tokenize_smiles_list, tokenize_formula_list, process_formulae, featurize_stoichiometry, TokenizerWrapper
from ..utils.formula_index import FormulaIsomerIndex
from ..utils.smiles_analysis import find_rare_fragment_outliers, compute_fragment_weighting
from ..models.components import generator as _generator_module

RDLogger.logger().setLevel(RDLogger.CRITICAL)

atom_elements = ['C', 'O', 'N', 'S', 'P', 'F', 'Cl', 'Br', 'I']

# Element order for the [B, 10] atom count vector: H,C,O,N,S,P,F,Cl,Br,I
_FORMULA_ELEM_ORDER = ["H", "C", "O", "N", "S", "P", "F", "Cl", "Br", "I"]
_FORMULA_ELEM_IDX   = {e: i for i, e in enumerate(_FORMULA_ELEM_ORDER)}
_FORMULA_RE = __import__("re").compile(r"([A-Z][a-z]?)(\d*)")

def _formula_to_counts(formula_str: str) -> torch.Tensor:
    """Parse a RDKit formula string (e.g. 'C6H12O6') to a [10] long count tensor.

    Unrecognised elements are silently ignored.  Missing elements get count 0.
    """
    counts = torch.zeros(10, dtype=torch.long)
    for elem, num in _FORMULA_RE.findall(formula_str):
        idx = _FORMULA_ELEM_IDX.get(elem)
        if idx is not None:
            counts[idx] = int(num) if num else 1
    return counts

def _formulas_to_count_tensor(formulas: List[str]) -> torch.Tensor:
    """Convert a list of RDKit formula strings to a stacked [N, 10] long tensor."""
    return torch.stack([_formula_to_counts(f) for f in formulas])


def _make_molecule_collate_fn(pad_id: int, has_isomers: bool = False, has_fg: bool = False) -> Callable:
    """Return a collate function that pads SMILES sequences to the batch maximum length.

    Batch items are 5- or 6-tuples:
      (spec, smiles_tokens, formula, frag_weights_or_isomers, fingerprint[, fg_labels])

    When ``has_isomers=True`` the fourth element is a list of tokenized isomer
    tensors (variable K per sample, variable L per tensor), stacked into a
    ``[B, K_max, L_max]`` long tensor.

    The fifth element is always a float32 fingerprint tensor ``[fp_bits]``.

    When ``has_fg=True`` a sixth element ``[B, N_FG_CLASSES]`` float32 binary
    tensor of functional group labels is appended.
    """
    def collate_fn(batch):
        if has_isomers and has_fg:
            specs, smiles_list, formulas, isomer_lists, fps, fg_labels_list = zip(*batch)
        elif has_isomers:
            specs, smiles_list, formulas, isomer_lists, fps = zip(*batch)
        elif has_fg:
            specs, smiles_list, formulas, frag_weights, fps, fg_labels_list = zip(*batch)
        else:
            specs, smiles_list, formulas, frag_weights, fps = zip(*batch)

        main = (
            torch.stack(specs),
            pad_sequence(smiles_list, batch_first=True, padding_value=pad_id),
            torch.stack(formulas),
        )
        fp_tensor = torch.stack(fps)  # [B, fp_bits]
        fg_tensor = torch.stack(fg_labels_list) if has_fg else None  # [B, N_FG] or None

        if not has_isomers:
            result = main + (torch.tensor(frag_weights, dtype=torch.float32), fp_tensor)
            return result + (fg_tensor,) if has_fg else result

        K_max = max((len(il) for il in isomer_lists), default=0)
        if K_max == 0:
            B = len(specs)
            result = main + (torch.zeros(B, 0, 1, dtype=torch.long), fp_tensor)
            return result + (fg_tensor,) if has_fg else result

        L_max = max(
            (t.shape[0] for il in isomer_lists for t in il),
            default=1,
        )

        padded_batch = []
        for il in isomer_lists:
            seqs = []
            for t in il:
                padded = torch.zeros(L_max, dtype=torch.long)
                padded[: t.shape[0]] = t
                seqs.append(padded)
            while len(seqs) < K_max:
                seqs.append(torch.zeros(L_max, dtype=torch.long))
            padded_batch.append(torch.stack(seqs))  # [K_max, L_max]

        result = main + (torch.stack(padded_batch), fp_tensor)  # [B, K_max, L_max], [B, fp_bits]
        return result + (fg_tensor,) if has_fg else result

    return collate_fn

# ----------------------
# DATASET
# ----------------------

class MoleculeDataset(Dataset):
    def __init__(
        self,
        raw_spectra: np.ndarray,
        smiles_tensor: torch.Tensor,
        atom_counts_tensor: torch.Tensor,
        frag_tensor: torch.Tensor,
        transform: Optional[Callable] = None,
        smiles_strs: Optional[List[str]] = None,
        formula_strs: Optional[List[str]] = None,
        isomer_index: Optional["FormulaIsomerIndex"] = None,
        fp_radius: int = 2,
        fp_bits: int = 2048,
        fg_labels: Optional[torch.Tensor] = None,
        spec_index: Optional[np.ndarray] = None,
        views: Optional[np.ndarray] = None,
        smooth_sigmas: Optional[List[float]] = None,
    ):
        self.raw_spectra = raw_spectra
        self.spec_index = spec_index  # row -> stored spectrum (indexed augmentation), None = one per row
        self.views = views            # row -> spectral view code (utils.augmentations.spectral_view)
        self.smooth_sigmas = smooth_sigmas
        self.smiles = smiles_tensor
        self.atom_counts = atom_counts_tensor
        self.frag_weights = (
            frag_tensor.float()
            if isinstance(frag_tensor, torch.Tensor)
            else torch.tensor(frag_tensor, dtype=torch.float32)
        )
        self.transform = transform
        self.smiles_strs = smiles_strs
        self.formula_strs = formula_strs
        self.isomer_index = isomer_index
        self.fp_radius = fp_radius
        self.fp_bits = fp_bits
        self.fg_labels = fg_labels  # [N, N_FG_CLASSES] float32 or None

    def __len__(self):
        return len(self.smiles)

    def _get_fp(self, idx: int) -> torch.Tensor:
        if self.smiles_strs is None:
            return torch.zeros(self.fp_bits, dtype=torch.float32)
        mol = Chem.MolFromSmiles(self.smiles_strs[idx])
        if mol is None:
            return torch.zeros(self.fp_bits, dtype=torch.float32)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=self.fp_radius, nBits=self.fp_bits)
        arr = np.zeros(self.fp_bits, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        return torch.from_numpy(arr)

    def __getitem__(self, idx):
        raw = self.raw_spectra[idx if self.spec_index is None else int(self.spec_index[idx])]
        if self.views is not None and self.views[idx]:
            raw = spectral_view(raw, int(self.views[idx]), self.smooth_sigmas)
        spec = torch.from_numpy(raw)
        if self.transform is not None:
            spec = self.transform(spec)
        fp = self._get_fp(idx)
        if self.isomer_index is not None:
            isomers = self.isomer_index.get_isomers(
                self.formula_strs[idx], self.smiles_strs[idx]
            )
            base = (spec, self.smiles[idx], self.atom_counts[idx], isomers, fp)
        else:
            base = (spec, self.smiles[idx], self.atom_counts[idx], self.frag_weights[idx], fp)
        if self.fg_labels is not None:
            return base + (self.fg_labels[idx],)
        return base


class GANSpectraDataset(Dataset):
    def __init__(
        self,
        raw_sim: np.ndarray,
        raw_exp: np.ndarray,
        transform: Optional[Callable] = None,
    ):
        self.raw_sim = raw_sim
        self.raw_exp = raw_exp
        self.transform = transform

    def __len__(self):
        return len(self.raw_sim)

    def __getitem__(self, idx):
        sim = torch.from_numpy(self.raw_sim[idx])
        exp = torch.from_numpy(self.raw_exp[idx])
        if self.transform is not None:
            sim = self.transform(sim)
            exp = self.transform(exp)
        return {'A': sim, 'B': exp}


# ----------------------
# DATAMODULE
# ----------------------

class SmilesDataModule(LightningDataModule):
    def __init__(
        self,
        batch_size: int,
        n_cpus: int,
        data_path: str,
        tokenizer: Any,
        smiles_column: str,
        ir_column: str,
        smiles_vocab_size: int,
        formula_vocab_size: int,
        max_smiles_len: int,
        ir_seq_len: int,
        spectra_length: int,
        patch_size: int,
        trained_vocab_path: str,
        data_ref: Any,  # raw pd.DataFrame delivered via Ray
        spectrum_mode: str = "continuous",  # "continuous" | "discretized" | "ma_standardized"
        truncated_length: int = 1725,       # continuous mode: output length
        scale: int = 99,                    # discretized mode: quantisation ceiling
        slice_start: int = 125,             # discretized mode: spectrum slice start
        slice_end: int = 1750,              # discretized mode: spectrum slice end
        val_split: float = 0.2,
        augmentations: List[str] = [],
        n_smiles_augments: int = 6,
        # MA-standardized mode params
        ma_global_mean: Optional[float] = None,
        ma_global_std: Optional[float] = None,
        interpolate_650_3900: bool = False,
        # isomer oracle loss support
        use_isomer_loss: bool = False,
        max_isomers_per_sample: int = 8,
        # k-fold cross-validation support
        fold_index: Optional[int] = None,
        n_folds: int = 5,
        # CycleGAN domain transfer
        gan_checkpoint: Optional[str] = None,
        gan_generator: str = "genX",
        gan_truncated_length: Optional[int] = None,
        formula_tokenizer_path: Optional[str] = None,
        formula_as_counts: bool = False,
        max_formula_len: Optional[int] = None,
        spectral_views: List[str] = [],
        smooth_sigmas: List[float] = [0.75, 1.25],
        extra_train_path: Optional[str] = None,
        test_verbosity: int = 100,
        remove_outlier_min_count: int = 0,
        separate_test: bool = False,
        use_cache: bool = False,
        interp_target_length: Optional[int] = None,
        # targeted (underrepresentation-aware) augmentation
        targeted_aug_mode: str = 'fg',
        targeted_aug_max_augments: int = 4,
        targeted_aug_target_percentile: float = 0.5,
        # auxiliary FG classification head support
        compute_fg_labels: bool = False,
        # splits: a manifest from scripts/data/make_splits.py (molecule-grouped,
        # train/val/test/excluded per parquet row); without one, a 3-way random split
        # over unique SMILES strings is used (legacy, warns)
        split_manifest: Optional[str] = None,
        split_fractions: List[float] = (0.8, 0.1, 0.1),
        split_seed: int = 42,
        # keep this fraction of the training molecules (seeded by split_seed); val/test untouched
        train_fraction: float = 1.0,
        # seed for SMILES enumeration (None = unseeded RDKit global RNG)
        aug_seed: Optional[int] = None,
        # per-molecule fragment-rarity weights (only the ce_frag loss uses them)
        compute_frag_weights: bool = False,
        cache_dir: str = "/app/results/data_cache",
    ):
        self.batch_size = batch_size
        self.n_cpus = n_cpus
        self.data_path = data_path
        self.val_split = val_split
        self.smiles_column = smiles_column
        self.ir_column = ir_column
        self.smiles_vocab_size = smiles_vocab_size
        self.formula_vocab_size = formula_vocab_size
        self.max_smiles_len = max_smiles_len
        self.ir_seq_len = ir_seq_len
        self.spectra_length = spectra_length
        self.patch_size = patch_size
        self.augmentations = augmentations
        self.n_smiles_augments = n_smiles_augments
        self.data_ref = data_ref
        self.spectrum_mode = spectrum_mode
        self.truncated_length = truncated_length
        self.scale = scale
        self.slice_start = slice_start
        self.slice_end = slice_end
        self.ma_global_mean = ma_global_mean
        self.ma_global_std = ma_global_std
        self.interpolate_650_3900 = interpolate_650_3900
        self.use_isomer_loss = use_isomer_loss
        self.max_isomers_per_sample = max_isomers_per_sample
        self.fold_index = fold_index
        self.n_folds = n_folds
        self.gan_checkpoint = gan_checkpoint
        self.gan_generator = gan_generator
        self.gan_truncated_length = gan_truncated_length
        self.formula_tokenizer_path = formula_tokenizer_path
        self.formula_as_counts = formula_as_counts
        self.fixed_formula_len = max_formula_len  # None: longest training formula + 4 (legacy)
        self.spectral_views = list(spectral_views)  # on-the-fly views of the training spectra (shift, smooth)
        self.smooth_sigmas = list(smooth_sigmas)
        self.extra_train_path = extra_train_path    # extra training rows (smiles + spectrum), unaugmented
        self.test_verbosity = test_verbosity
        self.remove_outlier_min_count = remove_outlier_min_count
        self.separate_test = separate_test
        self.use_cache = use_cache
        self.interp_target_length = interp_target_length
        self.targeted_aug_mode = targeted_aug_mode
        self.targeted_aug_max_augments = targeted_aug_max_augments
        self.targeted_aug_target_percentile = targeted_aug_target_percentile
        self.compute_fg_labels = compute_fg_labels
        self.split_manifest = split_manifest
        self.split_fractions = tuple(split_fractions)
        self.split_seed = split_seed
        self.train_fraction = train_fraction
        self.aug_seed = aug_seed
        self.compute_frag_weights = compute_frag_weights
        self.cache_dir = cache_dir
        self.split_summary: dict = {}

        self.trained_vocab_path = trained_vocab_path
        raw_tok = instantiate(tokenizer) if isinstance(tokenizer, DictConfig) else tokenizer
        self.tokenizer = TokenizerWrapper(raw_tok, trained_vocab_path)

        super().__init__()

    # ------------------------------------------------------------------
    # Disk cache helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _file_key(path: Optional[str]) -> Optional[str]:
        if not path:
            return None
        try:
            st = os.stat(path)
            return f"{path}:{st.st_mtime:.3f}:{st.st_size}"
        except OSError:
            return f"{path}:missing"

    def _get_cache_path(self) -> str:
        try:
            stat = os.stat(self.data_path)
            file_key = f"{stat.st_mtime:.3f}:{stat.st_size}"
        except OSError:
            file_key = "missing"
        key_str = json.dumps({
            'file': file_key,
            'mode': self.spectrum_mode,
            'trunc': self.truncated_length,
            'scale': self.scale,
            'slice': f"{self.slice_start}:{self.slice_end}",
            'max_smi': self.max_smiles_len,
            'form_tok': self.formula_tokenizer_path,
            'smi_tok': getattr(self, 'trained_vocab_path', ''),
            'interp': self.interpolate_650_3900,
            'interp_target': self.interp_target_length,
            'outlier': self.remove_outlier_min_count,
            'fold': self.fold_index,
            'separate_test': self.separate_test,
            'manifest': self._file_key(self.split_manifest),
            'split': [list(self.split_fractions), self.split_seed],
            **({'train_fraction': self.train_fraction} if self.train_fraction < 1 else {}),
            # augmentation settings only matter when augmenting (one cache across seeds otherwise)
            'aug': [list(self.augmentations), self.n_smiles_augments, self.aug_seed] if self.augmentations else [],
            'frag_w': self.compute_frag_weights,
            **({'views': [self.spectral_views, self.smooth_sigmas]} if self.spectral_views else {}),
            **({'extra': self._file_key(self.extra_train_path)} if self.extra_train_path else {}),
        }, sort_keys=True)
        h = hashlib.md5(key_str.encode()).hexdigest()[:16]
        return os.path.join(self.cache_dir, f"{h}.pt")

    def _try_load_cache(self):
        if self.use_cache == False:
            return None
        path = self._get_cache_path()
        if not os.path.exists(path):
            return None
        print(f"PREPROCESSING: Cache hit — loading from {path}")
        try:
            return torch.load(path, map_location='cpu', weights_only=False)
        except Exception as e:
            print(f"PREPROCESSING: Cache load failed ({e}), rebuilding...")
            os.remove(path)
            return None

    def _save_cache(self, cache: dict):
        if self.use_cache == False:
            return
        path = self._get_cache_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"PREPROCESSING: Saving cache to {path}")
        torch.save(cache, path, pickle_protocol=4)

    # ------------------------------------------------------------------
    # Vectorized spectra normalization (continuous / wu_normalized modes)
    # ------------------------------------------------------------------

    def _normalize_spectra_batch(self, arr: np.ndarray) -> np.ndarray:
        """Per-sample min-max normalize and truncate in a single vectorized pass."""
        arr = np.ascontiguousarray(arr[:, :self.truncated_length], dtype=np.float32)
        mins = arr.min(axis=1, keepdims=True)
        maxs = arr.max(axis=1, keepdims=True)
        rng = maxs - mins
        rng[rng == 0] = 1.0
        arr -= mins
        arr /= rng
        return arr

    def _normalize_spectra_wu_batch(
        self, arr: np.ndarray, target_length: Optional[int] = None
    ) -> np.ndarray:
        """Per-sample max-only normalize, truncate, and optionally interpolate.

        Mirrors Wu et al.'s norm_spectrum: x / max(x), result in [0, 1].
        Unlike min-max normalization this preserves the baseline offset,
        so the relative height of absorption bands is retained.

        When ``target_length`` is given, the normalized spectrum is linearly
        interpolated from ``truncated_length`` to ``target_length`` points.
        This resamples the same wavenumber range at higher density, matching
        Wu et al.'s 3200-point input (patch_size=8 → 400 patches).
        ``target_length`` must be divisible by the model's patch_size.
        """
        arr = np.ascontiguousarray(arr[:, :self.truncated_length], dtype=np.float32)
        maxs = arr.max(axis=1, keepdims=True)
        maxs[maxs == 0] = 1.0
        arr /= maxs
        if target_length is not None and target_length != arr.shape[1]:
            from scipy.interpolate import interp1d
            x_old = np.linspace(0.0, 1.0, arr.shape[1])
            x_new = np.linspace(0.0, 1.0, target_length)
            arr = interp1d(x_old, arr, kind='linear', axis=1)(x_new).astype(np.float32)
        return arr

    # ------------------------------------------------------------------
    # Spectrum transform factory
    # ------------------------------------------------------------------

    def _build_spectrum_transform(self) -> Callable:
        """Return a per-sample callable that processes a 1-D spectrum tensor."""
        if self.spectrum_mode == "discretized":
            s, e, scale = self.slice_start, self.slice_end, self.scale

            def transform(x: torch.Tensor) -> torch.Tensor:
                x = x[s:e]
                mn, mx = x.min(), x.max()
                r = mx - mn
                if r == 0:
                    return torch.zeros(e - s, 1, dtype=torch.float32)
                return ((x - mn) / r * scale).int().float().unsqueeze(-1)

        elif self.spectrum_mode == "ma_standardized":
            # MA paper approach: global z-score standardization using
            # dataset-wide mean/std of non-zero values, then truncate
            mean = self.ma_global_mean
            std = self.ma_global_std
            trunc = self.truncated_length

            def transform(x: torch.Tensor) -> torch.Tensor:
                x = (x - mean) / std
                return x[:trunc]

        elif self.spectrum_mode == "wu_normalized":
            # Wu et al. approach: divide by per-sample maximum, result in [0, 1].
            # Preserves baseline offset unlike min-max normalization.
            # Mirrors DatasetDataLoader.py norm_spectrum(spectrum, bounds=(0,99))
            # adapted to continuous floats (no integer quantization).
            trunc = self.truncated_length

            def transform(x: torch.Tensor) -> torch.Tensor:
                mx = x.max()
                x = (x / mx) if mx > 0 else torch.zeros_like(x)
                return x[:trunc]

        else:  # continuous
            trunc = self.truncated_length

            def transform(x: torch.Tensor) -> torch.Tensor:
                mn, mx = x.min(), x.max()
                r = mx - mn
                x = (x - mn) / r if r > 0 else torch.zeros_like(x)
                return x[:trunc]

        return transform

    @staticmethod
    def _load_gan_generator(ckpt_path: str, gen_name: str) -> torch.nn.Module:
        """Load a single generator (genX or genY) from a CycleGAN checkpoint."""
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state_dict = ckpt["state_dict"]
        prefix = f"{gen_name}."
        gen_state = {
            k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)
        }
        model = _generator_module.get_model()
        model.load_state_dict(gen_state)
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        return model

    # ------------------------------------------------------------------
    # Data preparation
    # ------------------------------------------------------------------

    def _fits(self, smiles: str) -> bool:
        """True when the tokenized SMILES (incl. BOS/EOS) fits in max_smiles_len."""
        return len(self.tokenizer.encode(smiles)) <= self.max_smiles_len

    @staticmethod
    def _smiles_to_formula(smiles_str: str) -> str:
        try:
            mol = Chem.MolFromSmiles(smiles_str)
            if mol is None:
                return ""
            return CalcMolFormula(mol)
        except Exception:
            return ""

    @staticmethod
    def _to_spectra_array(list_of_specs: list) -> np.ndarray:
        if len(list_of_specs) == 0:
            return np.empty((0, 0), dtype=np.float32)
        arr = np.asarray(list_of_specs, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return arr

    def _formulate_data(self, df: pd.DataFrame) -> dict:
        """Split, augment, tokenise, and featurise raw data into arrays ready for datasets."""
        if self.ir_column != 'y':
            return self._formulate_gan_data(df)
        return self._formulate_molecule_data(df)

    def _split_molecule_data(self, df: pd.DataFrame):
        """Return (train_df, valid_df, test_df); every split is non-empty and disjoint."""
        smi = self.smiles_column
        if self.split_manifest:
            if self.split_manifest.endswith((".csv", ".csv.gz")):
                m = pd.read_csv(self.split_manifest, usecols=["row_idx", "smiles", "split"],
                                keep_default_na=False, dtype={"smiles": str})
            else:
                m = pq.read_table(self.split_manifest, columns=["row_idx", "smiles", "split"]) \
                      .to_pandas(ignore_metadata=True)
            if len(m) != len(df) or not np.array_equal(m["smiles"].to_numpy(), df[smi].to_numpy()) \
                    or not np.array_equal(m["row_idx"].to_numpy(), np.arange(len(df))):
                raise ValueError(
                    f"split manifest {self.split_manifest} does not match the data "
                    f"({len(m)} manifest rows vs {len(df)} data rows, or SMILES differ). "
                    "Rebuild it with scripts/data/make_splits.py for this parquet.")
            split = m["split"].to_numpy()
            parts = {name: df[split == name].reset_index(drop=True) for name in ("train", "val", "test")}
            excluded = int((split == "excluded").sum())
            print(f"PREPROCESSING: split manifest {os.path.basename(self.split_manifest)}: "
                  f"train {len(parts['train'])} / val {len(parts['val'])} / test {len(parts['test'])}"
                  f" (excluded {excluded})")
        else:
            print("PREPROCESSING: WARNING: no split_manifest; using a random 3-way split over "
                  "unique SMILES strings (not molecule-standardised). Use make_splits.py for "
                  "reported results.")
            df = df.drop_duplicates(subset=[smi], keep="first")
            df = df[df[smi].notna() & (df[smi] != "")].reset_index(drop=True)
            order = np.random.default_rng(self.split_seed).permutation(len(df))
            n_tr = int(round(self.split_fractions[0] * len(df)))
            n_va = int(round(self.split_fractions[1] * len(df)))
            idx = {"train": order[:n_tr], "val": order[n_tr:n_tr + n_va], "test": order[n_tr + n_va:]}
            parts = {k: df.iloc[np.sort(v)].reset_index(drop=True) for k, v in idx.items()}
            excluded = 0

        if self.fold_index is not None:
            # k-fold over train ∪ val; the test split stays fixed
            from sklearn.model_selection import KFold
            pool = pd.concat([parts["train"], parts["val"]], ignore_index=True)
            kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.split_seed)
            tr, va = list(kf.split(pool))[self.fold_index]
            parts["train"] = pool.iloc[tr].reset_index(drop=True)
            parts["val"] = pool.iloc[va].reset_index(drop=True)

        for name, part in parts.items():
            if len(part) == 0:
                raise ValueError(f"split '{name}' is empty")
        self.split_summary = {k: len(v) for k, v in parts.items()}
        self.split_summary["excluded"] = excluded
        return parts["train"], parts["val"], parts["test"]

    def _formulate_molecule_data(self, df: pd.DataFrame) -> dict:
        df = df.reset_index(drop=True)
        print(f'PREPROCESSING: Size of raw dataset:             {len(df)}')
        train_df, valid_df, test_df = self._split_molecule_data(df)
        if self.train_fraction < 1:
            mols = pd.Series(train_df[self.smiles_column].unique())
            keep = set(mols.sample(frac=self.train_fraction, random_state=self.split_seed))
            train_df = train_df[train_df[self.smiles_column].isin(keep)].reset_index(drop=True)
            print(f"PREPROCESSING: train_fraction={self.train_fraction}: kept {len(keep)}/{len(mols)} "
                  f"training molecules ({len(train_df)} rows)")
        if self.remove_outlier_min_count > 0:
            train_df = find_rare_fragment_outliers(train_df).reset_index(drop=True)
            print(f"PREPROCESSING: Train size after outlier removal: {len(train_df)}")

        # fragment-rarity weights from training molecules only (neutral elsewhere)
        if self.compute_frag_weights:
            train_df = compute_fragment_weighting(train_df)
        else:
            train_df = train_df.assign(fragment_weight=1.0)
        valid_df = valid_df.assign(fragment_weight=1.0)
        test_df = test_df.assign(fragment_weight=1.0)

        # training targets longer than max_smiles_len would lose EOS when truncated: drop them
        n_tr = len(train_df)
        train_df = train_df[[self._fits(s) for s in train_df[self.smiles_column]]].reset_index(drop=True)
        if len(train_df) < n_tr:
            print(f"PREPROCESSING: Dropped {n_tr - len(train_df)} training molecules whose SMILES "
                  f"exceed max_smiles_len={self.max_smiles_len}")
        for name, part in (("val", valid_df), ("test", test_df)):
            n_long = sum(not self._fits(s) for s in part[self.smiles_column])
            if n_long:
                print(f"PREPROCESSING: WARNING: {n_long} {name} targets exceed max_smiles_len "
                      f"(kept; scored against the original SMILES)")

        train_smiles = train_df[self.smiles_column].tolist()
        train_spectra = train_df[self.ir_column].tolist()
        train_frag_weights = train_df['fragment_weight'].tolist()

        final_train_smiles: list = []
        final_train_spectra: list = []
        final_train_frag: list = []

        if self.augmentations:
            print(f"PREPROCESSING: Applying training augmentations: {self.augmentations}")

        has_targeted_hs  = 'targeted_horiz_shift' in self.augmentations
        has_targeted_smi = 'targeted_smiles' in self.augmentations
        targeted_counts: Optional[np.ndarray] = None
        if has_targeted_hs or has_targeted_smi:
            import os as _os
            _n_workers = min(16, _os.cpu_count() or 8)
            print(
                f"PREPROCESSING: Computing targeted aug targets "
                f"(mode={self.targeted_aug_mode}, "
                f"target_pct={self.targeted_aug_target_percentile}, "
                f"max_aug={self.targeted_aug_max_augments})..."
            )
            targeted_counts = compute_targeted_aug_counts(
                train_smiles,
                mode=self.targeted_aug_mode,
                max_augments=self.targeted_aug_max_augments,
                target_percentile=self.targeted_aug_target_percentile,
                n_workers=_n_workers,
            )
            n_targeted = int((targeted_counts > 0).sum())
            print(
                f"PREPROCESSING: {n_targeted}/{len(train_smiles)} samples "
                f"selected for targeted augmentation "
                f"(+{int(targeted_counts.sum())} extra copies)"
            )

        indexed = bool(self.spectral_views or self.extra_train_path)
        final_train_spec_idx: list = []
        final_train_view: list = []
        if indexed:
            if targeted_counts is not None or 'horiz_shift' in self.augmentations:
                raise ValueError("spectral_views / extra_train_path do not combine with horiz_shift or targeted augmentation")
            self._augment_indexed(train_smiles, train_spectra, train_frag_weights, final_train_smiles,
                                  final_train_spectra, final_train_frag, final_train_spec_idx, final_train_view)

        for i, (s, spec, frag) in enumerate(zip(train_smiles, train_spectra, train_frag_weights) if not indexed else ()):
            final_train_smiles.append(s)
            final_train_spectra.append(spec)
            final_train_frag.append(frag)

            if 'horiz_shift' in self.augmentations:
                for a in horizontal_shift_augment(spec, n_augments=2):
                    final_train_smiles.append(s)
                    final_train_spectra.append(a)
                    final_train_frag.append(frag)

            if 'smiles' in self.augmentations:
                aug_seed = None if self.aug_seed is None else self.aug_seed * 1_000_003 + i
                for aug in smiles_augment(s, n_augments=self.n_smiles_augments, seed=aug_seed):
                    if not self._fits(aug):
                        continue  # enumerated SMILES too long: dropping keeps EOS in every target
                    final_train_smiles.append(aug)
                    final_train_spectra.append(spec)
                    final_train_frag.append(frag)

            if targeted_counts is not None:
                n_extra = int(targeted_counts[i])
                if n_extra > 0:
                    if has_targeted_hs:
                        for a in horizontal_shift_augment(spec, n_augments=n_extra):
                            final_train_smiles.append(s)
                            final_train_spectra.append(a)
                            final_train_frag.append(frag)
                    if has_targeted_smi:
                        for aug in smiles_augment(s, n_augments=n_extra):
                            final_train_smiles.append(aug)
                            final_train_spectra.append(spec)
                            final_train_frag.append(frag)

        final_valid_smiles = valid_df[self.smiles_column].tolist()
        final_valid_spectra = valid_df[self.ir_column].tolist()
        final_valid_frag = valid_df['fragment_weight'].tolist()

        final_test_smiles = test_df[self.smiles_column].tolist()
        final_test_spectra = test_df[self.ir_column].tolist()
        final_test_frag = test_df['fragment_weight'].tolist()

        # try stacking validation spectra; fall back to ragged-safe path
        try:
            spectra_valid_arr = np.stack(final_valid_spectra).astype(np.float32)
        except ValueError as e:
            print(f"CRITICAL: Validation spectra are ragged! {e}")
            lengths = [len(x) for x in final_valid_spectra]
            print(f"Unique lengths in validation: {set(lengths)}")
            spectra_valid_arr = self._to_spectra_array(final_valid_spectra)

        spectra_train_arr = self._to_spectra_array(final_train_spectra)

        from concurrent.futures import ThreadPoolExecutor
        n_workers = min(16, os.cpu_count() or 8)
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            train_formulas = list(ex.map(self._smiles_to_formula, final_train_smiles))
            valid_formulas = list(ex.map(self._smiles_to_formula, final_valid_smiles))
            test_formulas = (
                list(ex.map(self._smiles_to_formula, final_test_smiles))
                if final_test_smiles is not None else None
            )
        
        if self.formula_as_counts:
            # [N, 10] long tensors — H,C,O,N,S,P,F,Cl,Br,I counts parsed directly
            # from RDKit formula strings. No formula tokenizer needed. Works with
            # FormulaRegressionHead and IsomerContrastiveHead; incompatible with
            # FormulaAlignmentHead / DecoderFormulaHead (they need token IDs).
            formula_train_tok = _formulas_to_count_tensor(train_formulas)
            formula_valid_tok = _formulas_to_count_tensor(valid_formulas)
            formula_test_tok = _formulas_to_count_tensor(test_formulas) if test_formulas is not None else None
            self.max_formula_len = 10
            print(f"PREPROCESSING: formula_as_counts=True — batch[2] shape [B, 10]")
        else:
            train_formula_strings = process_formulae(train_formulas)   # ["C6 H12 O6", ...]
            from transformers import AutoTokenizer
            self.formula_tokenizer = TokenizerWrapper(
                AutoTokenizer.from_pretrained(self.formula_tokenizer_path)
            )
            # max_formula_len: longest tokenized formula (BOS + tokens + EOS) + small buffer
            longest = max(len(s.split()) for s in train_formula_strings) + 2  # +2 for BOS/EOS
            if self.fixed_formula_len is None:  # legacy: the length then depends on the training subset
                self.max_formula_len = longest + 2
            elif longest > self.fixed_formula_len:
                raise ValueError(f"data.max_formula_len={self.fixed_formula_len} < longest training formula ({longest} tokens)")
            else:
                # fixed, so the spectrum patches after the formula tokens keep their positions across runs
                self.max_formula_len = self.fixed_formula_len

            print(f"PREPROCESSING: MAX FORMULA LENGTH:              {self.max_formula_len}")

            valid_formula_strings = process_formulae(valid_formulas)

            formula_train_tok = tokenize_formula_list(
                train_formula_strings, self.formula_tokenizer, self.max_formula_len
            )
            formula_valid_tok = tokenize_formula_list(
                valid_formula_strings, self.formula_tokenizer, self.max_formula_len
            )
            if test_formulas is not None:
                test_formula_strings = process_formulae(test_formulas)
                formula_test_tok = tokenize_formula_list(
                    test_formula_strings, self.formula_tokenizer, self.max_formula_len
                )
            else:
                formula_test_tok = None

        smiles_train_tok = tokenize_smiles_list(final_train_smiles, self.tokenizer, self.max_smiles_len)
        smiles_valid_tok = tokenize_smiles_list(final_valid_smiles, self.tokenizer, self.max_smiles_len)
        smiles_test_tok = (
            tokenize_smiles_list(final_test_smiles, self.tokenizer, self.max_smiles_len)
            if final_test_smiles is not None else None
        )

        isomer_index = None
        if self.use_isomer_loss:
            isomer_index = FormulaIsomerIndex(max_isomers=self.max_isomers_per_sample)
            isomer_index.build(train_formulas, final_train_smiles, smiles_train_tok)
            n_multi = isomer_index.multi_formula_counts()
            print(
                f"FormulaIsomerIndex built: {len(isomer_index)} unique formulas, "
                f"{n_multi} with multiple isomers in training set"
            )

        spectra_test_arr = self._to_spectra_array(final_test_spectra) if final_test_spectra is not None else None

        # Vectorized pre-normalization for continuous/wu_normalized modes eliminates
        # the per-sample transform in __getitem__, which is a major DataLoader bottleneck.
        prenormalized = False
        if self.spectrum_mode == "continuous":
            spectra_train_arr = self._normalize_spectra_batch(spectra_train_arr)
            spectra_valid_arr = self._normalize_spectra_batch(spectra_valid_arr)
            if spectra_test_arr is not None:
                spectra_test_arr = self._normalize_spectra_batch(spectra_test_arr)
            prenormalized = True
        elif self.spectrum_mode == "wu_normalized":
            spectra_train_arr = self._normalize_spectra_wu_batch(spectra_train_arr, self.interp_target_length)
            spectra_valid_arr = self._normalize_spectra_wu_batch(spectra_valid_arr, self.interp_target_length)
            if spectra_test_arr is not None:
                spectra_test_arr = self._normalize_spectra_wu_batch(spectra_test_arr, self.interp_target_length)
            if self.interp_target_length is not None:
                if self.wavenumbers is not None:
                    from scipy.interpolate import interp1d
                    x_old = np.linspace(0.0, 1.0, len(self.wavenumbers))
                    x_new = np.linspace(0.0, 1.0, self.interp_target_length)
                    self.wavenumbers = interp1d(x_old, self.wavenumbers, kind='linear')(x_new).astype(np.float32)
                self.truncated_length = self.interp_target_length
            prenormalized = True

        return {
            "spectra_train": spectra_train_arr,
            "smiles_train": smiles_train_tok,
            "smiles_train_strs": final_train_smiles,
            "frag_train": final_train_frag,
            "formula_train": formula_train_tok,
            "formula_train_strs": train_formulas,
            "spectra_valid": spectra_valid_arr,
            "smiles_valid": smiles_valid_tok,
            "smiles_valid_strs": final_valid_smiles,
            "smiles_test_strs": final_test_smiles,
            "split_summary": self.split_summary,
            "formula_valid": formula_valid_tok,
            "frag_valid": final_valid_frag,
            "isomer_index": isomer_index,
            "spectra_prenormalized": prenormalized,
            "spectra_test": spectra_test_arr,
            "smiles_test": smiles_test_tok,
            "formula_test": formula_test_tok,
            "frag_test": final_test_frag,
            "spec_index_train": np.asarray(final_train_spec_idx, dtype=np.int32) if indexed else None,
            "view_train": np.asarray(final_train_view, dtype=np.int16) if indexed else None,
        }

    def _augment_indexed(self, smiles, spectra, frags, out_smiles, out_spectra, out_frag, out_idx, out_view):
        """Training rows that reference stored spectra by index; spectral views are built when read.

        Mirrors the offline `combined` augmentation of Alberts et al. (2025): each training spectrum also
        enters as its spectral views (spectral_views: `shift`, offsets 0 and 1; `smooth`, one per sigma)
        with the original SMILES, and its SMILES enumerations ('smiles' in augmentations) with the original
        spectrum. Rows from extra_train_path (e.g. their pseudo-experimental spectra of training molecules)
        are added once, unaugmented. Each spectrum is stored once, so memory does not grow with the views.
        """
        unknown = set(self.spectral_views) - {"shift", "smooth"}
        if unknown or self.spectrum_mode != "continuous":
            raise ValueError(f"spectral_views {sorted(unknown)} / spectrum_mode {self.spectrum_mode} not supported")
        views = [0]
        if "shift" in self.spectral_views:
            views += [SHIFT_VIEW, SHIFT_VIEW + 1]
        if "smooth" in self.spectral_views:
            views += [1 + k for k in range(len(self.smooth_sigmas))]

        def add(s, b, v, f):
            out_smiles.append(s); out_idx.append(b); out_view.append(v); out_frag.append(f)

        for i, (s, spec, frag) in enumerate(zip(smiles, spectra, frags)):
            b = len(out_spectra)
            out_spectra.append(spec)
            for v in views:
                add(s, b, v, frag)
            if 'smiles' in self.augmentations:
                aug_seed = None if self.aug_seed is None else self.aug_seed * 1_000_003 + i
                for aug in smiles_augment(s, n_augments=self.n_smiles_augments, seed=aug_seed):
                    if self._fits(aug):
                        add(aug, b, 0, frag)
        if self.extra_train_path:
            extra = pd.read_parquet(self.extra_train_path, columns=[self.smiles_column, self.ir_column])
            n0 = len(out_smiles)
            for s, spec in zip(extra[self.smiles_column], extra[self.ir_column]):
                if self._fits(s):
                    b = len(out_spectra)
                    out_spectra.append(np.asarray(spec, dtype=np.float32))
                    add(s, b, 0, 1.0)
            print(f"PREPROCESSING: extra_train_path: +{len(out_smiles) - n0} rows from {self.extra_train_path}")
        print(f"PREPROCESSING: indexed augmentation: {len(out_spectra)} stored spectra, {len(out_smiles)} "
              f"training rows (views {views})")

    def _formulate_gan_data(self, df: pd.DataFrame) -> dict:
        df = df.reset_index(drop=True)

        if self.fold_index is not None:
            from sklearn.model_selection import KFold
            kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=42)
            train_idx, val_idx = list(kf.split(df))[self.fold_index]
            train_df = df.iloc[train_idx].reset_index(drop=True)
            valid_df = df.iloc[val_idx].reset_index(drop=True)
        else:
            #train_df, valid_df = train_test_split(df, test_size=0.2, random_state=42)
            #train_df = train_df.reset_index(drop=True)
            #valid_df = valid_df.reset_index(drop=True)
            train_df = df[df['flag'] == 0].reset_index(drop=True)
            valid_df = df[df['flag'] == 1].reset_index(drop=True)

        return {
            "train_sim": self._to_spectra_array(train_df[self.smiles_column].tolist()),
            "train_exp": self._to_spectra_array(train_df[self.ir_column].tolist()),
            "valid_sim": self._to_spectra_array(valid_df[self.smiles_column].tolist()),
            "valid_exp": self._to_spectra_array(valid_df[self.ir_column].tolist()),
        }

    # ------------------------------------------------------------------
    # Lightning setup
    # ------------------------------------------------------------------

    def setup(self, stage: Optional[str] = None):
        # Lightning calls setup() again for test(); the datasets cover every stage, so build once
        if getattr(self, "_is_setup", False):
            return
        import time as _time
        _t0 = _time.perf_counter()
        self._setup_impl(stage)
        self._is_setup = True
        self.setup_seconds = _time.perf_counter() - _t0
        print(f"PREPROCESSING: datamodule setup took {self.setup_seconds:.1f}s")

    def _setup_impl(self, stage: Optional[str] = None):
        # ----------------------------------------------------------------
        # 1. Try disk cache — on a hit we never load the DataFrame at all,
        #    which means the GPU worker never copies ~20 GB into its address
        #    space on subsequent runs.
        # ----------------------------------------------------------------
        cache = self._try_load_cache()
        if cache is not None:
            data = cache['data']
            self.max_formula_len = cache.get('max_formula_len', 20)
            self.wavenumbers = cache.get('wavenumbers')
            self.ma_global_mean = cache.get('ma_global_mean', self.ma_global_mean)
            self.ma_global_std = cache.get('ma_global_std', self.ma_global_std)
            if 'truncated_length' in cache:
                self.truncated_length = cache['truncated_length']
            if not self.formula_as_counts and not hasattr(self, 'formula_tokenizer') and self.formula_tokenizer_path:
                from transformers import AutoTokenizer
                self.formula_tokenizer = TokenizerWrapper(
                    AutoTokenizer.from_pretrained(self.formula_tokenizer_path)
                )
        else:
            # ----------------------------------------------------------------
            # 2. Cache miss — load the DataFrame lazily.
            #    data_ref may be a Ray ActorHandle (preferred: deferred load)
            #    or an already-materialised DataFrame (legacy path).
            # ----------------------------------------------------------------
            actor_wavenumbers = None
            if hasattr(self.data_ref, 'get_data'):
                import ray
                print("PREPROCESSING: Loading DataFrame from DataProvider actor...")
                df = ray.get(self.data_ref.get_data.remote())
                if hasattr(self.data_ref, 'get_wavenumbers'):
                    actor_wavenumbers = ray.get(self.data_ref.get_wavenumbers.remote())
            else:
                df = self.data_ref

            # Optional: interpolate spectra from 400-3982 cm^-1 to 650-3900 cm^-1
            if self.interpolate_650_3900 and self.ir_column in df.columns:
                from scipy.interpolate import interp1d
                old_x = np.arange(400, 3982, 2)
                new_x = np.arange(650, 3900, 2)
                def _interpolate_spectrum(spec):
                    if spec is None or len(spec) == 0:
                        return spec
                    f = interp1d(old_x[:len(spec)], spec, fill_value="extrapolate")
                    return f(new_x).tolist()
                df = df.copy()
                df[self.ir_column] = df[self.ir_column].apply(_interpolate_spectrum)
                print(f"Interpolated spectra to 650-3900 cm^-1 ({len(new_x)} points)")

            # Extract wavenumbers before freeing the DataFrame
            self.wavenumbers: Optional[np.ndarray] = None
            if actor_wavenumbers is not None:
                if self.spectrum_mode == 'discretized':
                    self.wavenumbers = actor_wavenumbers[self.slice_start:self.slice_end]
                else:
                    self.wavenumbers = actor_wavenumbers[:self.truncated_length]
            elif 'x' in df.columns:
                raw_x = df['x'].iloc[0]
                if raw_x is not None:
                    raw_x = np.asarray(raw_x, dtype=np.float32)
                    if self.spectrum_mode == 'discretized':
                        self.wavenumbers = raw_x[self.slice_start:self.slice_end]
                    else:
                        self.wavenumbers = raw_x[:self.truncated_length]
            elif 'qm9s' in self.data_path or 'full' in self.data_path: # set qm9s specific range
                print("PREPROCESSING: wavenumbers inferred for QM9S dataset.\n")
                raw_x = np.arange(500, 4001, 1, dtype=np.float32)
                self.wavenumbers = raw_x[:self.truncated_length]
            elif 'pseudo' in self.data_path: # set pseudo-experimental specific range
                print("PREPROCESSING: wavenumbers inferred for pseudo-experimental dataset.\n")
                raw_x = np.linspace(550, 3800, 1625, dtype=np.float32)
                self.wavenumbers = raw_x[:self.truncated_length]
            elif 'gaff' in self.data_path: # set GAFF simulated data specific range
                print("PREPROCESSING: wavenumbers inferred for GAFF simulated dataset.\n")
                raw_x = np.linspace(400, 3982, 1791, dtype=np.float32)
                self.wavenumbers = raw_x[:self.truncated_length]
            else:
                print("\nwavenumbers column not found in data.\n")

            data = self._formulate_data(df)
            # Free the DataFrame immediately — it can be ~20 GB and is no
            # longer needed now that processed arrays have been built.
            del df
            gc.collect()

            # Compute MA global stats from raw training spectra
            if self.spectrum_mode == "ma_standardized" and self.ma_global_mean is None:
                train_spectra = data.get("spectra_train")
                if train_spectra is not None:
                    nonzero = train_spectra[train_spectra != 0]
                    self.ma_global_mean = float(nonzero.mean())
                    self.ma_global_std = float(nonzero.std())
                    print(f"Computed MA global stats: mean={self.ma_global_mean:.4f}, std={self.ma_global_std:.4f}")

            self._save_cache({
                'data': data,
                'max_formula_len': getattr(self, 'max_formula_len', 20),
                'wavenumbers': self.wavenumbers,
                'ma_global_mean': self.ma_global_mean,
                'ma_global_std': self.ma_global_std,
                'truncated_length': self.truncated_length,
            })

        # ----------------------------------------------------------------
        # 3. Build transform (skipped when spectra are already pre-normalised)
        # ----------------------------------------------------------------
        prenormalized = data.get('spectra_prenormalized', False)
        final_length = self.truncated_length

        if prenormalized and self.gan_checkpoint is None:
            transform = None
        else:
            if self.gan_checkpoint is not None and self.gan_truncated_length is not None:
                self.truncated_length = self.gan_truncated_length
            transform = self._build_spectrum_transform()
            self.truncated_length = final_length

            if self.gan_checkpoint is not None:
                assert self.gan_generator in ("genX", "genY"), (
                    f"gan_generator must be 'genX' or 'genY', got '{self.gan_generator}'"
                )
                print(
                    f"Loading CycleGAN generator '{self.gan_generator}'"
                    f" from {self.gan_checkpoint}"
                )
                gan_model = self._load_gan_generator(self.gan_checkpoint, self.gan_generator)
                base_transform = transform
                target_len = final_length

                def transform(x, _base=base_transform, _gan=gan_model, _tgt=target_len):
                    x = _base(x)
                    with torch.no_grad():
                        x = _gan(x.unsqueeze(0).unsqueeze(0)).squeeze(0).squeeze(0)
                    return x[:_tgt]

        # ----------------------------------------------------------------
        # Compute FG labels for training samples when the aux head is enabled.
        # Labels are derived from smiles_train_strs (which includes augmented
        # copies) — enumerated/shifted copies of the same molecule produce
        # the same labels, so no special augmentation handling is needed here.
        # ----------------------------------------------------------------
        fg_train_labels: Optional[torch.Tensor] = None
        if self.compute_fg_labels and self.ir_column == 'y':
            from ..utils.aux_heads import compute_fg_labels_array, FG_CLASS_NAMES, N_FG_CLASSES
            train_strs = data.get("smiles_train_strs")
            if train_strs:
                _n_fg_workers = min(16, os.cpu_count() or 8)
                print(f"PREPROCESSING: Computing FG labels for {len(train_strs)} training samples...")
                fg_arr = compute_fg_labels_array(train_strs, n_workers=_n_fg_workers)
                fg_train_labels = torch.from_numpy(fg_arr)
                freq = fg_arr.mean(axis=0)
                col_w = max(len(n) for n in FG_CLASS_NAMES) + 2
                for name, f in zip(FG_CLASS_NAMES, freq):
                    print(f"  {name:<{col_w}} {f:.3f}")

        if self.ir_column != 'y':
            self.train_dataset = GANSpectraDataset(data["train_sim"], data["train_exp"], transform)
            self.val_dataset   = GANSpectraDataset(data["valid_sim"], data["valid_exp"], transform)
            self._train_collate_fn = None
            self._val_collate_fn = None
        else:
            isomer_index = data.get("isomer_index")
            self.train_dataset = MoleculeDataset(
                data["spectra_train"], data["smiles_train"], data["formula_train"], data['frag_train'], transform,
                smiles_strs=data.get("smiles_train_strs"),
                formula_strs=data.get("formula_train_strs"),
                isomer_index=isomer_index,
                fg_labels=fg_train_labels,
                spec_index=data.get("spec_index_train"),
                views=data.get("view_train"),
                smooth_sigmas=self.smooth_sigmas,
            )
            self.val_dataset = MoleculeDataset(
                data["spectra_valid"], data["smiles_valid"], data["formula_valid"], data['frag_valid'], transform,
                smiles_strs=data.get("smiles_valid_strs"),
            )
            pad_id = self.tokenizer.pad_token_id
            self._train_collate_fn = _make_molecule_collate_fn(
                pad_id,
                has_isomers=(isomer_index is not None),
                has_fg=(fg_train_labels is not None),
            )
            self._val_collate_fn = _make_molecule_collate_fn(pad_id, has_isomers=False)

        if self.ir_column == 'y':
            if data.get('spectra_test') is None:
                raise ValueError("no test split in the processed data (stale cache?); "
                                 "the test set must never fall back to the validation set")
            self.test_dataset = MoleculeDataset(
                data["spectra_test"], data["smiles_test"], data["formula_test"], data["frag_test"], transform,
                smiles_strs=data.get("smiles_test_strs"),
            )
            self.split_summary = data.get("split_summary", self.split_summary)
        else:
            self.test_dataset = self.val_dataset  # CycleGAN: no molecule targets

    # ------------------------------------------------------------------
    # Dataloaders
    # ------------------------------------------------------------------

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            num_workers=self.n_cpus,
            shuffle=True,
            persistent_workers=(self.n_cpus > 0),
            pin_memory=True,
            prefetch_factor=(4 if self.n_cpus > 0 else None),
            collate_fn=self._train_collate_fn,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            num_workers=self.n_cpus,
            shuffle=False,
            persistent_workers=(self.n_cpus > 0),
            pin_memory=True,
            prefetch_factor=(4 if self.n_cpus > 0 else None),
            collate_fn=self._val_collate_fn,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            num_workers=self.n_cpus,
            shuffle=False,
            persistent_workers=(self.n_cpus > 0),
            pin_memory=True,
            prefetch_factor=(4 if self.n_cpus > 0 else None),
            collate_fn=self._val_collate_fn,
        )
