import os
import wandb
from pytorch_lightning.callbacks import Callback
from pytorch_lightning.loggers import WandbLogger
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from tqdm import tqdm
import torch
import gc

from .base import BaseSmilesLogger, _FP_METHODS
import matformer.utils.plotting as plotting
from matformer.utils.smiles_analysis import draw_2d_structure
from matformer.utils.rejection_sampling import reject_by_formula, topk_accuracy_from_filtered
from matformer.utils.conformal import (
    canonical, rank_score, compute_qhat, get_fg_class, mondrian_qhat, empirical_coverage
)
from matformer.utils.mcs_analysis import analyze_beams
from matformer.utils.fragment_accuracy import (
    analyze_fragment_accuracy, aggregation_to_results_df, analyze_fragment_difficulty
)
from matformer.utils.brics_analysis import (
    analyze_brics_accuracy, brics_class_metrics_to_df
)
from matformer.utils.scaffold_analysis import analyze_scaffold_accuracy
from matformer.utils.narrowing import ReferenceLibrary, ShardedReferenceLibrary, narrowing_power_batch
from matformer.utils.coca_retrieval import CocaRetrieverIndex
from matformer.evaluation.metrics import aggregate, per_sample_table

_ATTN_VIZ_CAP = 20   # max per-sample FG maps to render for the per-prediction gallery
_UMAP_SAMPLE_CAP = 2000  # subsample cap to keep UMAP tractable on large test sets

_FG_SMARTS = {
    "Alcohol":         "[OX2H][CX4;!$(C([OX2H])[O,S,#7,#15])]",
    "Carboxylic Acid": "[CX3](=O)[OX2H1]",
    "Ether":           "[OD2]([#6])[#6]",
    "Alkene":          "[CX3]=[CX3]",
    "Benzene":         "c1ccccc1",
    "Primary Amine":   "[NX3;H2;!$(NC=[!#6]);!$(NC#[!#6])][#6]",
    "Amide":           "[NX3][CX3](=[OX1])[#6]",
    "Sulfide":         "[#16X2H0]",
}
_FG_COLORS = {
    "Alcohol":         "#e41a1c",
    "Carboxylic Acid": "#ff7f00",
    "Ether":           "#4daf4a",
    "Alkene":          "#377eb8",
    "Benzene":         "#984ea3",
    "Primary Amine":   "#a65628",
    "Amide":           "#f781bf",
    "Sulfide":         "#17becf",
    "Other":           "#cccccc",
}
# Precompile SMARTS queries once at import time
_FG_QUERIES = {fg: Chem.MolFromSmarts(smarts) for fg, smarts in _FG_SMARTS.items()}

# Fragment label categories (SMARTS proxies matching the custom fragmenter's label space)
_FRAG_CAT_SMARTS = {
    'Aromatic':                      '[a]',
    'Non-Aromatic Ring':             '[R;!a]',
    'Aliphatic':                     '[CX4;!r]',
    'Aromatic Substituent':          '[a]-[#6,#7,#8,#16;!r]',
    'Non-Aromatic Ring Substituent': '[R;!a]-[#6,#7,#8,#16;!r]',
}
_FRAG_CAT_COLORS = {
    'Aromatic':                      '#8b5cf6',
    'Non-Aromatic Ring':             '#f97316',
    'Aliphatic':                     '#10b981',
    'Aromatic Substituent':          '#3b82f6',
    'Non-Aromatic Ring Substituent': '#f43f5e',
    'Other':                         '#cccccc',
}
_FRAG_CAT_QUERIES = {k: Chem.MolFromSmarts(v) for k, v in _FRAG_CAT_SMARTS.items()}

# BRICS structural class categories for UMAP coloring
_BRICS_CLASS_SMARTS = {
    'Ether/Ester':      '[#6][OX2][#6]',
    'Hydroxyl/Alcohol': '[OX2H]',
    'Aliphatic Chain':  '[CX4H2;!r][CX4H2;!r][CX4H2;!r]',
    'Aromatic Ring':    'a1aaaaa1',
    'Amide/Lactam':     '[CX3](=O)[NX3]',
    'Halogen':          '[#6][F,Cl,Br,I]',
    'N-Heterocycle':    '[#7;a]',
}
_BRICS_CARBONYL_PAT = Chem.MolFromSmarts('[CX3](=O)')
_BRICS_AMIDE_PAT    = Chem.MolFromSmarts('[CX3](=O)[NX3]')
_BRICS_CLASS_COLORS = {
    'Ether/Ester':          '#ef4444',
    'Hydroxyl/Alcohol':     '#f97316',
    'Aliphatic Chain':      '#84cc16',
    'Carbonyl (non-amide)': '#06b6d4',
    'Aromatic Ring':        '#8b5cf6',
    'Amide/Lactam':         '#ec4899',
    'Halogen':              '#64748b',
    'N-Heterocycle':        '#f59e0b',
    'Other':                '#cccccc',
}
_BRICS_CLASS_QUERIES = {k: Chem.MolFromSmarts(v) for k, v in _BRICS_CLASS_SMARTS.items()}
# Display order: 7 SMARTS-driven classes, then the computed special cases
_BRICS_CLASS_ORDER = [
    'Ether/Ester', 'Hydroxyl/Alcohol', 'Aliphatic Chain',
    'Carbonyl (non-amide)', 'Aromatic Ring', 'Amide/Lactam',
    'Halogen', 'N-Heterocycle', 'Other',
]

def _read_gallery_smiles(path: str, cap: int | None = None) -> list[str]:
    """Read SMILES for the CoCa retrieval gallery from a plain text file.

    Accepts either one SMILES per line, or PubChem's ``CID<tab>SMILES`` format
    (the trailing whitespace-delimited token is taken as the SMILES). Blank
    lines and duplicates are dropped; reading stops once *cap* unique SMILES
    have been collected.
    """
    smiles: list[str] = []
    seen: set[str] = set()
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            smi = parts[-1] if len(parts) >= 2 else parts[0]
            if smi in seen:
                continue
            seen.add(smi)
            smiles.append(smi)
            if cap is not None and len(smiles) >= cap:
                break
    return smiles


class TestSmilesLogger(BaseSmilesLogger):
    def __init__(self, potential_ks=[1, 5, 10, 20], draw_structures=False, verbosity=2,
                 umap_table=False, embedding_umap=False, rejection_sampling=False,
                 conformal=False, alpha=0.1, mcs=False, fragment_analysis=False,
                 narrowing=False, narrowing_ref_path=None,
                 narrowing_ha_margin=2, narrowing_tanimoto=0.3,
                 rag_enabled=False, rag_index_path=None, rag_k=5,
                 rag_rerank_weight=0.0, rag_coca_weight=0.0,
                 coca_gallery_index_path=None, coca_gallery_smiles_path=None,
                 coca_gallery_max=100000, predictions_dir=None, table_max_samples=500,
                 candidates_k=10):
        super().__init__()
        # per-sample predictions are written here (<dir>/<run_id>/test_predictions.parquet)
        self.predictions_dir = predictions_dir
        self.table_max_samples = table_max_samples  # rows in the W&B per-beam table
        self.candidates_k = candidates_k            # unique valid candidates kept per sample
        self._n_seen = 0
        self.potential_ks = potential_ks
        self.draw_structures = draw_structures
        self.verbosity = verbosity
        self.umap_table = umap_table
        self.embedding_umap = embedding_umap
        self.rejection_sampling = rejection_sampling
        self.conformal = conformal
        self.alpha = alpha
        self.mcs = mcs
        self.fragment_analysis = fragment_analysis
        self.narrowing = narrowing
        self.narrowing_ref_path = narrowing_ref_path
        self.narrowing_ha_margin = narrowing_ha_margin
        self.narrowing_tanimoto = narrowing_tanimoto
        self.rag_enabled = rag_enabled
        self.rag_index_path = rag_index_path
        self.rag_k = rag_k
        self.rag_rerank_weight = rag_rerank_weight
        self.rag_coca_weight = rag_coca_weight
        # CoCa large-gallery retrieval: rank each true SMILES against an external
        # distractor corpus (e.g. PubChem) instead of only the in-test molecules.
        self.coca_gallery_index_path = coca_gallery_index_path
        self.coca_gallery_smiles_path = coca_gallery_smiles_path
        self.coca_gallery_max = coca_gallery_max
        self._coca_gallery: CocaRetrieverIndex | None = None
        self._gallery_canon = None  # cached canonical SMILES of the gallery
        self._rag_index: CocaRetrieverIndex | None = None
        self._ref_lib = None
        if narrowing and narrowing_ref_path is not None:
            path = str(narrowing_ref_path)
            if os.path.isdir(path):
                # Sharded directory (PubChem scale)
                self._ref_lib = ShardedReferenceLibrary(path)
            elif path.endswith(".npz"):
                # Single .npz (training-corpus scale)
                self._ref_lib = ReferenceLibrary.from_npz(path)
            else:
                self._ref_lib = ReferenceLibrary.from_smiles_file(path)
            print(f"[NarrowingPower] Loaded reference library: {len(self._ref_lib)} compounds")
        self.results = []  # Store decoded strings here instead of tensors in model

    def on_test_start(self, trainer, pl_module):
        """Load or build reference libraries and attach RAG index to the model."""
        self._n_seen = 0
        self.results.clear()
        if self.verbosity != 1:
            print(f"[TestSmilesLogger] WARNING: verbosity={self.verbosity} evaluates only every "
                  f"{self.verbosity}-th test batch; reported metrics cover a subset.")
        # --- Narrowing power reference library ---
        if self.narrowing and self._ref_lib is None:
            dm = trainer.datamodule
            smiles_strs = getattr(
                getattr(dm, "train_dataset", None), "smiles_strs", None
            ) if dm is not None else None
            if smiles_strs is None:
                print("[NarrowingPower] WARNING: datamodule.train_dataset.smiles_strs not found, "
                      "skipping narrowing power. Provide narrowing_ref_path instead.")
            else:
                print(f"[NarrowingPower] Building reference library from {len(smiles_strs)} training SMILES...")
                self._ref_lib = ReferenceLibrary.from_smiles_list(smiles_strs)
                print(f"[NarrowingPower] Reference library ready: {len(self._ref_lib)} valid compounds")

        # CoCa beam scoring weight — independent of retrieval index
        if self.rag_coca_weight > 0 and getattr(pl_module, "_coca_enabled", False):
            pl_module.rag_coca_weight = self.rag_coca_weight
            print(f"[RAG] CoCa beam scoring enabled: weight={self.rag_coca_weight}")

        # --- CoCa large-gallery retrieval corpus (distractor pool for R@k) ---
        _gallery_requested = (self.coca_gallery_index_path is not None
                              or self.coca_gallery_smiles_path is not None)
        if _gallery_requested and self._coca_gallery is None:
            # Corpus retrieval is an optional add-on: any failure here (missing
            # file, non-CoCa model, build error) must degrade to in-test-set
            # retrieval rather than abort the whole test run and its other metrics.
            if not getattr(pl_module, "_coca_enabled", False):
                print("[CoCaGallery] WARNING: gallery configured but model has CoCa "
                      "disabled; retrieval will fall back to the in-test set only.")
            else:
                try:
                    if self.coca_gallery_index_path is not None:
                        print(f"[CoCaGallery] Loading prebuilt CoCa gallery from "
                              f"{self.coca_gallery_index_path} …")
                        self._coca_gallery = CocaRetrieverIndex.from_npz(
                            self.coca_gallery_index_path
                        )
                        print(f"[CoCaGallery] Loaded {len(self._coca_gallery)} embeddings.")
                    elif not os.path.isfile(self.coca_gallery_smiles_path):
                        print(f"[CoCaGallery] WARNING: SMILES file not found at "
                              f"{self.coca_gallery_smiles_path}; skipping corpus "
                              f"retrieval. (It must live on the PVC, e.g. /app/data/…, "
                              f"since working_dir=./src does not upload data/.)")
                    else:
                        smiles = _read_gallery_smiles(self.coca_gallery_smiles_path,
                                                      cap=self.coca_gallery_max)
                        if smiles:
                            device = str(pl_module.device)
                            print(f"[CoCaGallery] Encoding {len(smiles)} SMILES through "
                                  f"the model's CoCa path (device={device}) …")
                            self._coca_gallery = CocaRetrieverIndex.build(
                                smiles, pl_module, device=device
                            )
                            print(f"[CoCaGallery] Gallery ready: "
                                  f"{len(self._coca_gallery)} embeddings.")
                        else:
                            print(f"[CoCaGallery] WARNING: no SMILES read from "
                                  f"{self.coca_gallery_smiles_path}; skipping corpus "
                                  f"retrieval.")
                except Exception as e:
                    self._coca_gallery = None
                    print(f"[CoCaGallery] WARNING: gallery setup failed ({type(e).__name__}: "
                          f"{e}); skipping corpus retrieval, continuing with in-test-set "
                          f"retrieval.")

        # --- CoCa RAG index ---
        if not self.rag_enabled:
            return
        if not getattr(pl_module, "_coca_enabled", False):
            print("[RAG] WARNING: rag_enabled=True but model has CoCa disabled; skipping RAG.")
            return

        if self._rag_index is None:
            if self.rag_index_path is not None:
                print(f"[RAG] Loading CoCa index from {self.rag_index_path} …")
                self._rag_index = CocaRetrieverIndex.from_npz(self.rag_index_path)
                print(f"[RAG] Loaded {len(self._rag_index)} embeddings.")
            else:
                # Build from training corpus on-the-fly
                dm = trainer.datamodule
                smiles_strs = getattr(
                    getattr(dm, "train_dataset", None), "smiles_strs", None
                ) if dm is not None else None
                if smiles_strs is None:
                    print("[RAG] WARNING: datamodule.train_dataset.smiles_strs not found; "
                          "skipping RAG. Provide rag_index_path instead.")
                    return
                device = str(pl_module.device)
                print(f"[RAG] Building CoCa index from {len(smiles_strs)} training SMILES …")
                self._rag_index = CocaRetrieverIndex.build(
                    smiles_strs, pl_module, device=device
                )
                print(f"[RAG] Index ready: {len(self._rag_index)} embeddings.")

        # Attach retriever to model so predict_step can access it
        pl_module.rag_retriever = self._rag_index
        pl_module.rag_k = self.rag_k
        pl_module.rag_rerank_weight = self.rag_rerank_weight
        print(f"[RAG] Retriever attached: k={self.rag_k}, rerank_weight={self.rag_rerank_weight}")

    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        first_index = self._n_seen                 # test dataloader is unshuffled
        self._n_seen += len(outputs["targets"])
        if batch_idx % self.verbosity == 0:
            targets = outputs["targets"]  # [B, S]
            preds = outputs["preds"]      # [B, K, S]
            scores = outputs.get("scores")
            spectra = outputs['spectra']
            attn_weights = outputs.get("attn_weights")  # [B, seq_len, num_patches] or None

            # Ground truth = the dataset's original SMILES (token targets may be truncated)
            dm = getattr(trainer, "datamodule", None)
            orig = getattr(getattr(dm, "test_dataset", None), "smiles_strs", None)
            if orig is not None:
                true_smiles = list(orig[first_index:first_index + len(targets)])
            else:
                true_smiles = pl_module.tokenizer.batch_decode(targets, skip_special_tokens=True)

            # Decode predicted SMILES (each beam up to its EOS)
            batch_preds = []
            for sample_beams in preds:
                decoded_beams = pl_module.tokenizer.batch_decode(sample_beams, skip_special_tokens=True)
                batch_preds.append([b.replace(' ', '') for b in decoded_beams])

            gradcam = outputs.get("gradcam")            # [B, spectra_len] CPU tensor or None
            attn_gradcam = outputs.get("attn_gradcam")  # [B, seq_len, num_patches] CPU or None
            encoder_emb      = outputs.get("encoder_emb")       # [B, d_model] CPU or None
            smiles_emb       = outputs.get("smiles_emb")        # [B, d_model] CPU or None
            coca_spectrum_emb = outputs.get("coca_spectrum_emb") # [B, latent_dim] CPU or None
            coca_smiles_emb   = outputs.get("coca_smiles_emb")   # [B, latent_dim] CPU or None

            # Store as simple strings.
            # Attention weights and GradCAM are stored only for correct top-1
            # predictions so that the aggregate FG attention plot is backed by
            # the full set of matches rather than an arbitrary positional slice.
            for i, (t, p_list, s_list) in enumerate(zip(true_smiles, batch_preds, spectra)):
                t_clean = t.replace(' ', '')
                entry = {
                    "index": first_index + i,
                    "target": t_clean,
                    "beams": p_list,  # all beams, score order (exported)
                    "scores": scores[i].float().cpu().tolist() if scores is not None else None,
                    # downstream analyses see the deployable list: unique valid candidates
                    "preds": self._unique_valid(p_list),
                    "spectra": s_list,
                    "attn_weights": None,
                    "gradcam": None,
                    "attn_gradcam": None,
                    "encoder_emb":      encoder_emb[i]       if encoder_emb       is not None else None,
                    "smiles_emb":       smiles_emb[i]        if smiles_emb        is not None else None,
                    "coca_spectrum_emb": coca_spectrum_emb[i] if coca_spectrum_emb is not None else None,
                    "coca_smiles_emb":   coca_smiles_emb[i]   if coca_smiles_emb   is not None else None,
                }
                if attn_weights is not None:
                    entry["attn_weights"] = attn_weights[i].cpu()
                    if gradcam is not None:
                        entry["gradcam"] = gradcam[i].numpy()  # already on CPU
                    if attn_gradcam is not None:
                        entry["attn_gradcam"] = attn_gradcam[i].cpu()
                self.results.append(entry)
    
    def on_test_epoch_end(self, trainer, pl_module):
        if not self.results:
            return
        
        # --- Accuracy metrics: shared evaluation protocol (matformer.evaluation) ---
        table = per_sample_table([e["target"] for e in self.results],
                                 [e["beams"] for e in self.results])
        metrics = aggregate(table, n_boot=1000)
        n = metrics["n"]
        active_ks = [k for k in self.potential_ks if k <= self.candidates_k]  # used by later analyses
        pl_module.log("test/n_samples", float(n))
        for k in (1, 5, 10):
            pl_module.log(f"Top_{k} %", metrics[f"top{k}"]["acc"])               # unique valid
            pl_module.log(f"test/top{k}", metrics[f"top{k}"]["acc"])
            pl_module.log(f"test/top{k}_stereo", metrics[f"top{k}_stereo"]["acc"])
            pl_module.log(f"test/top{k}_raw", metrics[f"top{k}_raw"]["acc"])
        for key in ("validity_top1_raw", "mean_unique_valid_in_beam", "mean_unique_valid_in_top10_raw",
                    "frac_with_10_unique_valid", "mean_mw_std_unique_top10"):
            pl_module.log(f"test/{key}", float(metrics[key]))
        for key, val in metrics.items():
            if key.startswith("tanimoto_") or key in ("formula_match", "mw_abs_err_mean_valid_top1"):
                pl_module.log(f"test/{key}", float(val))
        self._export_predictions(trainer, table, metrics)

        # per-beam W&B table for inspection (first table_max_samples samples)
        cols = ["Sample_ID", "Rank", "Target_SMILES", "Candidate_SMILES", "Is_Match", "Tanimoto_to_Target"]
        test_table = wandb.Table(columns=cols)
        for entry, row in zip(self.results[:self.table_max_samples], table.itertuples()):
            for r, cand in enumerate(entry["preds"]):
                test_table.add_data(entry["index"], r + 1, entry["target"], cand,
                                    row.hit_rank == r + 1, round(self._get_tanimoto(entry["target"], cand), 3))
        all_int_divs = [self._calculate_internal_diversity(e["preds"]) for e in self.results]
        pl_module.log("mean_int_div", np.mean(all_int_divs))

        # --- Continuous and property-level metrics ---
        _COMPLEXITY_BINS = [("small", 0, 15), ("medium", 15, 30), ("large", 30, 9999)]

        top1_tans = {fp: [] for fp in _FP_METHODS}
        best_tans  = {fp: [] for fp in _FP_METHODS}
        ranks_list = []
        formula_hits, mw_errs, ha_errs, dou_errs, valid_flags = [], [], [], [], []
        complexity_tans = {name: [] for name, _, _ in _COMPLEXITY_BINS}

        for entry in self.results:
            true_s = entry["target"]
            pred_list = entry["preds"]

            top1_sims = self._get_tanimoto_multi(true_s, pred_list[0])
            for fp, v in top1_sims.items():
                top1_tans[fp].append(v)

            best_sims = {fp: 0.0 for fp in _FP_METHODS}
            for p in pred_list:
                sims = self._get_tanimoto_multi(true_s, p)
                for fp, v in sims.items():
                    if v > best_sims[fp]:
                        best_sims[fp] = v
            for fp, v in best_sims.items():
                best_tans[fp].append(v)

            ranks_list.append(rank_score(true_s, pred_list))

            t_props = self._mol_props(true_s)
            p_props = self._mol_props(pred_list[0])
            valid_flags.append(p_props is not None)

            if t_props is not None:
                formula_hits.append(p_props is not None and p_props["formula"] == t_props["formula"])
                if p_props is not None:
                    mw_errs.append(abs(p_props["mw"] - t_props["mw"]))
                    ha_errs.append(abs(p_props["ha"] - t_props["ha"]))
                    dou_errs.append(abs(p_props["dou"] - t_props["dou"]))

            ha = t_props["ha"] if t_props else 0
            for bin_name, lo, hi in _COMPLEXITY_BINS:
                if lo <= ha < hi:
                    complexity_tans[bin_name].append(top1_sims["morgan"])
                    break

        beam_cap = len(self.results[0]["preds"])
        for fp in _FP_METHODS:
            pl_module.log(f"tanimoto/{fp}/mean_top1",        float(np.mean(top1_tans[fp])))
            pl_module.log(f"tanimoto/{fp}/median_top1",      float(np.median(top1_tans[fp])))
            pl_module.log(f"tanimoto/{fp}/oracle_best_beam", float(np.mean(best_tans[fp])))
        pl_module.log("rank/mean",                 float(np.mean(ranks_list)))
        pl_module.log("rank/median",               float(np.median(ranks_list)))
        pl_module.log("rank/oracle_rate",          float(np.mean([r <= beam_cap for r in ranks_list])))
        pl_module.log("chem/validity_rate",        float(np.mean(valid_flags)))
        if formula_hits:
            pl_module.log("chem/formula_accuracy", float(np.mean(formula_hits)))
        if mw_errs:
            pl_module.log("chem/mw_mae",           float(np.mean(mw_errs)))
        if ha_errs:
            pl_module.log("chem/heavy_atom_mae",   float(np.mean(ha_errs)))
        if dou_errs:
            pl_module.log("chem/dou_mae",          float(np.mean(dou_errs)))
        for bin_name, tans in complexity_tans.items():
            if tans:
                pl_module.log(f"tanimoto/morgan/top1_{bin_name}", float(np.mean(tans)))

        # --- Rejection sampling: filter by molecular formula match ---
        if self.rejection_sampling:
            all_preds = [entry["preds"] for entry in self.results]
            all_targets = [entry["target"] for entry in self.results]
            filtered = reject_by_formula(all_preds, all_targets)
            rejected_metrics = topk_accuracy_from_filtered(filtered, all_targets, active_ks)
            for metric_name, value in rejected_metrics.items():
                pl_module.log(metric_name, value)
            print(f"Rejection sampling metrics: {rejected_metrics}")

        # --- Conformal Prediction ---
        if self.conformal and len(self.results) >= 4:
            rng = np.random.default_rng(42)
            indices = rng.permutation(len(self.results))
            half = len(indices) // 2
            cal_idx, test_idx = indices[:half], indices[half:]

            cal_entries  = [self.results[i] for i in cal_idx]
            test_entries = [self.results[i] for i in test_idx]

            cal_ranks  = np.array([rank_score(e["target"], e["preds"]) for e in cal_entries])
            test_ranks = np.array([rank_score(e["target"], e["preds"]) for e in test_entries])

            # Global CP
            q_hat_global = compute_qhat(cal_ranks, self.alpha)
            cov_global   = empirical_coverage(test_ranks, q_hat_global)
            nominal      = 1.0 - self.alpha

            pl_module.log("conformal/q_hat",              float(q_hat_global))
            pl_module.log("conformal/empirical_coverage", cov_global)
            pl_module.log("conformal/nominal_coverage",   nominal)
            print(
                f"[Conformal] To achieve {nominal:.0%} coverage: "
                f"include top-{int(q_hat_global)} beams "
                f"(empirical: {cov_global:.1%})"
            )

            # Mondrian CP
            cal_fg_labels = [
                get_fg_class(canonical(e["target"]) or e["target"]) for e in cal_entries
            ]
            test_fg_labels = [
                get_fg_class(canonical(e["target"]) or e["target"]) for e in test_entries
            ]
            mondrian_qhats = mondrian_qhat(cal_ranks, cal_fg_labels, self.alpha)

            if mondrian_qhats:
                mondrian_table = wandb.Table(
                    columns=["FG_Class", "N_Cal", "Q_hat", "Empirical_Coverage", "Nominal_Coverage"]
                )
                cal_labels_arr  = np.array(cal_fg_labels)
                test_labels_arr = np.array(test_fg_labels)

                for fg, qh in mondrian_qhats.items():
                    n_cal = int(np.sum(cal_labels_arr == fg))
                    test_mask = test_labels_arr == fg
                    if test_mask.sum() > 0:
                        fg_cov = empirical_coverage(test_ranks[test_mask], qh)
                    else:
                        fg_cov = float("nan")
                    mondrian_table.add_data(fg, n_cal, int(qh), round(fg_cov, 4), nominal)

                trainer.logger.experiment.log({"conformal/mondrian_table": mondrian_table})

        # --- MCS Residual Analysis ---
        if self.mcs:
            mcs_agg = analyze_beams(self.results, timeout=2)
            pl_module.log("mcs/mean_coverage", float(np.mean(mcs_agg.coverages)))
            pl_module.log("mcs/median_coverage", float(np.median(mcs_agg.coverages)))
            pl_module.log("mcs/perfect_rate", float(np.mean(mcs_agg.coverages == 1.0)))

            # Log top residual categories
            for label, count in mcs_agg.residual_counts.most_common(10):
                print(f"  MCS residual: {label} = {count}")

            if isinstance(trainer.logger, WandbLogger):
                # Residual category table
                mcs_table = wandb.Table(columns=["Error_Category", "Count", "Fraction"])
                total_residuals = sum(mcs_agg.residual_counts.values())
                for label, count in mcs_agg.residual_counts.most_common():
                    frac = count / total_residuals if total_residuals > 0 else 0.0
                    mcs_table.add_data(label, count, round(frac, 4))
                trainer.logger.experiment.log({"mcs/residual_categories": mcs_table})

                fig = plotting.create_mcs_residual_figure(mcs_agg)
                if fig is not None:
                    trainer.logger.experiment.log({"mcs/residual_analysis": wandb.Image(fig)})
                    plt.close(fig)

        # --- Fragment-level Accuracy ---
        if self.fragment_analysis:
            frag_agg = analyze_fragment_accuracy(self.results)
            n_s = len(frag_agg.per_sample)
            mpr = float(np.mean([
                not c.missing and not c.extra for c in frag_agg.per_sample
            ])) if n_s else 0.0
            perfect_recall_rate = float(sum(
                1 for c in frag_agg.per_sample if not c.missing
            ) / n_s) if n_s else 0.0
            hallucination_only_rate = float(sum(
                1 for c in frag_agg.per_sample if not c.missing and c.extra
            ) / n_s) if n_s else 0.0

            pl_module.log("fragment/mean_recall", frag_agg.mean_recall)
            pl_module.log("fragment/mean_precision", frag_agg.mean_precision)
            pl_module.log("fragment/mean_f1", frag_agg.mean_f1)
            pl_module.log("fragment/molecular_perfection_rate", mpr)
            pl_module.log("fragment/perfect_recall_rate", perfect_recall_rate)
            pl_module.log("fragment/hallucination_only_rate", hallucination_only_rate)

            # Per-beam count delta scalars (beam 1-based → 0-based index)
            if frag_agg.per_beam_count_deltas:
                for k in active_ks:
                    deltas = frag_agg.per_beam_count_deltas.get(k - 1, [])
                    if deltas:
                        pl_module.log(f"fragment/count_delta/top{k}",
                                      float(np.mean(deltas)))

            print(
                f"[Fragment] recall={frag_agg.mean_recall:.3f}  "
                f"precision={frag_agg.mean_precision:.3f}  "
                f"F1={frag_agg.mean_f1:.3f}  "
                f"MPR={mpr:.3f}  "
                f"perf_recall={perfect_recall_rate:.3f}  "
                f"hall_only={hallucination_only_rate:.3f}"
            )

            if isinstance(trainer.logger, WandbLogger):
                # Summary table of top missed/extra fragments
                frag_table = wandb.Table(
                    columns=["Fragment", "Label", "Shared", "Missed", "Extra",
                             "Total_GT", "Miss_Rate"]
                )
                all_frags = set(frag_agg.fragment_shared) | set(frag_agg.fragment_missing)
                for frag in sorted(all_frags,
                                   key=lambda f: frag_agg.fragment_missing.get(f, 0),
                                   reverse=True)[:50]:
                    smi, lbl = frag
                    shared = frag_agg.fragment_shared.get(frag, 0)
                    missed = frag_agg.fragment_missing.get(frag, 0)
                    extra = frag_agg.fragment_extra.get(frag, 0)
                    total_gt = shared + missed
                    miss_rate = missed / total_gt if total_gt > 0 else 0.0
                    frag_table.add_data(smi, lbl, shared, missed, extra,
                                        total_gt, round(miss_rate, 4))
                trainer.logger.experiment.log({"fragment/summary_table": frag_table})

                fig = plotting.create_fragment_accuracy_figure(frag_agg)
                if fig is not None:
                    trainer.logger.experiment.log(
                        {"fragment/accuracy_analysis": wandb.Image(fig)}
                    )
                    plt.close(fig)

                # Export results_df for use with plot_fragment_images_with_percentage
                frag_results_df = aggregation_to_results_df(frag_agg)
                trainer.logger.experiment.log({
                    "fragment/results_table": wandb.Table(dataframe=frag_results_df)
                })

                # Fragment difficulty analysis (frequent fragments only)
                diff_df = analyze_fragment_difficulty(frag_agg, min_total=10,
                                                     frequency_percentile=50.0)
                if not diff_df.empty:
                    trainer.logger.experiment.log({
                        "fragment/difficulty_table": wandb.Table(dataframe=diff_df.drop(
                            columns=["ring_sizes"], errors="ignore"
                        ))
                    })
                    fig = plotting.create_fragment_difficulty_figure(diff_df)
                    if fig is not None:
                        trainer.logger.experiment.log(
                            {"fragment/difficulty_analysis": wandb.Image(fig)}
                        )
                        plt.close(fig)

                # Cross-class confusion (missed GT class vs hallucinated pred class)
                fig = plotting.create_fragment_class_confusion(frag_agg)
                if fig is not None:
                    trainer.logger.experiment.log(
                        {"fragment/class_confusion": wandb.Image(fig)}
                    )
                    plt.close(fig)

                # Per-class breakdown: top missed vs top hallucinated fragments
                fig = plotting.create_fragment_class_breakdown(frag_agg)
                if fig is not None:
                    trainer.logger.experiment.log(
                        {"fragment/class_breakdown": wandb.Image(fig)}
                    )
                    plt.close(fig)

                # Per-beam count delta + sample category breakdown
                fig = plotting.create_fragment_count_figure(frag_agg, active_ks=active_ks)
                if fig is not None:
                    trainer.logger.experiment.log(
                        {"fragment/count_analysis": wandb.Image(fig)}
                    )
                    plt.close(fig)

        # --- BRICS Fragment Analysis ---
        if self.fragment_analysis:
            brics_agg = analyze_brics_accuracy(self.results)
            pl_module.log("brics/mean_recall",    brics_agg.mean_recall)
            pl_module.log("brics/mean_precision", brics_agg.mean_precision)
            pl_module.log("brics/mean_f1",        brics_agg.mean_f1)
            if brics_agg.class_metrics:
                macro_f1 = float(np.mean([m["f1"] for m in brics_agg.class_metrics.values()]))
                pl_module.log("brics/macro_f1", macro_f1)
                for cls, m in brics_agg.class_metrics.items():
                    safe_cls = cls.replace(" ", "_").replace("/", "_")
                    pl_module.log(f"brics/class_f1/{safe_cls}",        m["f1"])
                    pl_module.log(f"brics/class_recall/{safe_cls}",    m["recall"])
                    pl_module.log(f"brics/class_precision/{safe_cls}", m["precision"])
            print(
                f"[BRICS] recall={brics_agg.mean_recall:.3f}  "
                f"precision={brics_agg.mean_precision:.3f}  "
                f"F1={brics_agg.mean_f1:.3f}  "
                f"unique_gt_frags={len(brics_agg.fragment_gt_freq)}"
            )

            if isinstance(trainer.logger, WandbLogger):
                # Per-class metrics table
                cls_df = brics_class_metrics_to_df(brics_agg)
                if not cls_df.empty:
                    trainer.logger.experiment.log({
                        "brics/class_metrics_table": wandb.Table(dataframe=cls_df)
                    })

                fig = plotting.create_brics_accuracy_figure(brics_agg)
                if fig is not None:
                    trainer.logger.experiment.log(
                        {"brics/accuracy_analysis": wandb.Image(fig)}
                    )
                    plt.close(fig)

        # --- Scaffold Analysis ---
        if self.fragment_analysis:
            scaffold_res = analyze_scaffold_accuracy(
                self.results, ks=active_ks
            )
            for k, acc in scaffold_res.topk_murcko_acc.items():
                pl_module.log(f"scaffold/murcko_top{k}", acc)
            for k, acc in scaffold_res.topk_generic_acc.items():
                pl_module.log(f"scaffold/generic_top{k}", acc)
            pl_module.log("scaffold/n_unique",       scaffold_res.n_unique_murcko)
            pl_module.log("scaffold/acyclic_frac",   scaffold_res.acyclic_fraction)
            print(
                f"[Scaffold] Murcko top-1={scaffold_res.topk_murcko_acc.get(1, float('nan')):.3f}  "
                f"generic top-1={scaffold_res.topk_generic_acc.get(1, float('nan')):.3f}  "
                f"unique={scaffold_res.n_unique_murcko}  "
                f"acyclic={scaffold_res.acyclic_fraction:.1%}"
            )

            if isinstance(trainer.logger, WandbLogger):
                fig = plotting.create_scaffold_accuracy_figure(scaffold_res)
                if fig is not None:
                    trainer.logger.experiment.log(
                        {"scaffold/accuracy_analysis": wandb.Image(fig)}
                    )
                    plt.close(fig)

        # --- Narrowing Power ---
        if self.narrowing and self._ref_lib is not None:
            np_results = narrowing_power_batch(
                self.results, self._ref_lib,
                ha_margin=self.narrowing_ha_margin,
                tanimoto_threshold=self.narrowing_tanimoto,
            )
            pl_module.log("narrowing/mean", np_results["mean"])
            pl_module.log("narrowing/median", np_results["median"])
            pl_module.log("narrowing/std", np_results["std"])
            pl_module.log("narrowing/mean_pool_size", np_results["mean_pool_size"])
            pl_module.log("narrowing/mean_intersection", np_results["mean_intersection"])
            print(
                f"[NarrowingPower] mean={np_results['mean']:.3f}  "
                f"median={np_results['median']:.3f}  "
                f"avg pool={np_results['mean_pool_size']:.0f}  "
                f"avg intersection={np_results['mean_intersection']:.1f}"
            )

            if isinstance(trainer.logger, WandbLogger):
                # Per-sample narrowing power histogram
                nps = [r["narrowing_power"] for r in np_results["per_sample"]
                       if not np.isnan(r["narrowing_power"])]
                if nps:
                    fig, ax = plt.subplots(figsize=(8, 5))
                    ax.hist(nps, bins=40, color="teal", edgecolor="white", alpha=0.85)
                    ax.axvline(np_results["mean"], color="red", linestyle="--",
                               label=f"Mean = {np_results['mean']:.3f}")
                    ax.set_xlabel("Narrowing Power")
                    ax.set_ylabel("Count")
                    ax.set_title(
                        f"Beam Narrowing Power  |  "
                        f"τ={self.narrowing_tanimoto}  HA±{self.narrowing_ha_margin}  "
                        f"ref={len(self._ref_lib)}"
                    )
                    ax.legend()
                    plt.tight_layout()
                    trainer.logger.experiment.log(
                        {"narrowing/distribution": wandb.Image(fig)}
                    )
                    plt.close(fig)

        # log table to wandb backend
        trainer.logger.experiment.log({"test_results": test_table})

        # umap stuff - #TODO optimize
        if self.umap_table:
            self.log_smiles_umap(trainer, pl_module, self.results)
            
        # --- Plotting ---
        
        # --- Attention Heatmaps + Functional Group Attention Maps ---

        if isinstance(trainer.logger, WandbLogger):
            patch_size = getattr(pl_module, 'patch_size', None)
            wavenumbers = getattr(trainer.datamodule, 'wavenumbers', None)
            attn_images = []
            fg_attn_images = []

            for entry in self.results[:_ATTN_VIZ_CAP]:
                if entry["attn_weights"] is None:
                    continue
                weights_np = entry["attn_weights"].numpy()  # [seq_len, num_patches]

                spectra = entry['spectra'].cpu().numpy()

                # Per-token heatmap
                #fig = plotting.create_attention_heatmap(
                #    weights_np, entry["target"], entry["preds"][0]
                #)
                #attn_images.append(wandb.Image(fig))
                #plt.close(fig)

                # Per-functional-group heatmap at full spectrum resolution
                if patch_size is not None:
                    fig = plotting.create_fg_attention_map(
                        weights_np,
                        entry["target"],
                        entry["preds"][0],
                        patch_size=patch_size,
                        gradcam=entry.get("gradcam"),
                        spectra=spectra,
                        wavenumbers=wavenumbers,
                    )
                    if fig is not None:
                        fg_attn_images.append(wandb.Image(fig))
                        plt.close(fig)

            if attn_images:
                trainer.logger.experiment.log({"attention/test_maps": attn_images})
            if fg_attn_images:
                trainer.logger.experiment.log({"attention/test_funcgroup_maps": fg_attn_images})

            # Aggregate FG attention map — all correct predictions, single plot
            if patch_size is not None:
                fig = plotting.create_aggregate_fg_attention_map(
                    self.results,
                    patch_size=patch_size,
                    wavenumbers=wavenumbers,
                )
                if fig is not None:
                    trainer.logger.experiment.log(
                        {"attention/aggregate_fg_attention": wandb.Image(fig)}
                    )
                    plt.close(fig)

                # Aggregate token-type attention map (uses attn_gradcam when available)
                fig = plotting.create_aggregate_token_attention_map(
                    self.results,
                    patch_size=patch_size,
                    wavenumbers=wavenumbers,
                )
                if fig is not None:
                    trainer.logger.experiment.log(
                        {"attention/aggregate_token_attention": wandb.Image(fig)}
                    )
                    plt.close(fig)

                # Case study: 3 non-overlapping success/near-miss/failure sets
                for cs_idx, fig in enumerate(
                    plotting.create_case_study_figures(
                        self.results,
                        patch_size=patch_size,
                        wavenumbers=wavenumbers,
                        n=3,
                    )
                ):
                    trainer.logger.experiment.log(
                        {f"attention/case_study_{cs_idx + 1}": wandb.Image(fig)}
                    )
                    plt.close(fig)

        if isinstance(trainer.logger, WandbLogger):
            results_df = pd.DataFrame(self.results)
            fig = plotting.create_func_groups_figure(results_df)
            if fig is not None:
                trainer.logger.experiment.log({"test_func_group_performance": wandb.Image(fig)})
                plt.close(fig)
            fig = plotting.create_internal_diversity_histogram(all_int_divs)
            if fig is not None:
                trainer.logger.experiment.log({"test_internal_diversity_dist": wandb.Image(plt.gcf())})
                plt.close(fig)
            fig = plotting.create_property_distribution_plot(results_df)
            if fig is not None:
                trainer.logger.experiment.log({"test_property_distribution": wandb.Image(fig)})
                plt.close()

        # --- CoCa Alignment Metrics ---
        # Computed in the original high-dimensional latent space (not UMAP projection),
        # so the numbers are geometrically meaningful.
        # Gather spectrum/SMILES latents and targets in a single aligned pass so
        # row i of S, M and coca_targets always refer to the same test sample.
        _coca_triples = [
            (e["coca_spectrum_emb"], e["coca_smiles_emb"], e["target"])
            for e in self.results
            if e.get("coca_spectrum_emb") is not None
            and e.get("coca_smiles_emb") is not None
        ]
        if _coca_triples:
            S = torch.stack([t[0] for t in _coca_triples])  # [N, latent_dim], L2-normalised
            M = torch.stack([t[1] for t in _coca_triples])  # [N, latent_dim], L2-normalised
            coca_targets = [t[2] for t in _coca_triples]
            n = len(S)

            # Cosine similarity of each matched pair (diagonal of the full sim matrix)
            sim = S @ M.T                     # [N, N]
            pair_cos = sim.diagonal()         # [N] — cos(spec_i, smi_i)

            # Rank of the correct match: number of SMILES at least as similar as the
            # matched one (ties broken inclusively → rank >= 1 always).
            # Gallery = the in-test SMILES here.
            ranks = (sim >= pair_cos.unsqueeze(1)).sum(dim=1).float()  # [N]

            pl_module.log("coca/mean_pair_cosine", float(pair_cos.mean()))
            pl_module.log("coca/median_rank",      float(ranks.median()))
            pl_module.log("coca/retrieval_r1",     float((ranks <= 1).float().mean()))
            pl_module.log("coca/retrieval_r5",     float((ranks <= 5).float().mean()))
            pl_module.log("coca/retrieval_r10",    float((ranks <= 10).float().mean()))
            print(
                f"[CoCa] pair_cos={float(pair_cos.mean()):.3f}  "
                f"median_rank={float(ranks.median()):.1f}  "
                f"R@1={float((ranks<=1).float().mean()):.3f}  "
                f"R@5={float((ranks<=5).float().mean()):.3f}  "
                f"R@10={float((ranks<=10).float().mean()):.3f}  "
                f"(N={n})"
            )

            # --- Large-gallery retrieval against an external distractor corpus ---
            # Rank each true SMILES among the in-test set PLUS the external corpus
            # (e.g. PubChem). Distractors that are canonical duplicates of a query's
            # own target are excluded per-query so a stray copy never inflates rank.
            if self._coca_gallery is not None and len(self._coca_gallery) > 0:
                corpus_ranks = self._corpus_augmented_ranks(
                    S, pair_cos, ranks, coca_targets
                )
                G = len(self._coca_gallery)
                pl_module.log("coca/corpus_gallery_size",   float(G))
                pl_module.log("coca/corpus_median_rank",    float(corpus_ranks.median()))
                pl_module.log("coca/retrieval_r1_corpus",   float((corpus_ranks <= 1).float().mean()))
                pl_module.log("coca/retrieval_r5_corpus",   float((corpus_ranks <= 5).float().mean()))
                pl_module.log("coca/retrieval_r10_corpus",  float((corpus_ranks <= 10).float().mean()))
                print(
                    f"[CoCa][corpus G={G + n}]  "
                    f"median_rank={float(corpus_ranks.median()):.1f}  "
                    f"R@1={float((corpus_ranks<=1).float().mean()):.3f}  "
                    f"R@5={float((corpus_ranks<=5).float().mean()):.3f}  "
                    f"R@10={float((corpus_ranks<=10).float().mean()):.3f}"
                )

        # --- Encoder Embedding UMAP ---
        if self.embedding_umap and isinstance(trainer.logger, WandbLogger):
            self._log_embedding_umap(trainer)

        self.results.clear()
        gc.collect()
        torch.cuda.empty_cache()

    def _unique_valid(self, beams):
        """First candidates_k unique valid molecules in beam order, padded with ''."""
        from matformer.utils.chem_identity import molecule_key
        out, seen = [], set()
        for b in beams:
            k = molecule_key(b)
            if k is None or k in seen:
                continue
            seen.add(k)
            out.append(b)
            if len(out) == self.candidates_k:
                break
        return out + [""] * (self.candidates_k - len(out))

    def _export_predictions(self, trainer, table, metrics):
        """Write per-sample predictions (+ metrics JSON) for offline evaluation."""
        if not self.predictions_dir:
            return
        import json
        logger = getattr(trainer, "logger", None)
        run_id = getattr(getattr(logger, "experiment", None), "id", None) or "local"
        out_dir = os.path.join(self.predictions_dir, str(run_id))
        os.makedirs(out_dir, exist_ok=True)
        pred = pd.DataFrame({
            "index": [e["index"] for e in self.results],
            "target": [e["target"] for e in self.results],
            "preds": [e["beams"] for e in self.results],
            "scores": [e["scores"] for e in self.results],
        })
        path = os.path.join(out_dir, "test_predictions.parquet")
        pred.to_parquet(path, index=False)
        table.to_parquet(os.path.join(out_dir, "test_per_sample.parquet"), index=False)
        dm = getattr(trainer, "datamodule", None)
        with open(os.path.join(out_dir, "test_metrics.json"), "w") as f:
            json.dump({"metrics": metrics, "split_summary": getattr(dm, "split_summary", None),
                       "split_manifest": getattr(dm, "split_manifest", None)},
                      f, indent=2, default=float)
        print(f"[TestSmilesLogger] predictions written to {path}")
        if wandb.run is not None:
            art = wandb.Artifact(f"predictions-{run_id}", type="predictions")
            art.add_dir(out_dir)
            wandb.log_artifact(art)

    def on_test_end(self, trainer, pl_module):
        """Remove RAG state from the model after testing."""
        pl_module.rag_coca_weight = 0.0
        if self.rag_enabled:
            pl_module.rag_retriever = None
            pl_module.rag_k = 0
            pl_module.rag_rerank_weight = 0.0

    def _log_embedding_umap(self, trainer) -> None:
        """UMAP of both spectrum (encoder) and SMILES (decoder) embeddings, colored
        by functional group presence.  Logs 4 images to W&B:
          embedding/spectrum_umap_plain
          embedding/spectrum_umap_functional_groups
          embedding/smiles_umap_plain
          embedding/smiles_umap_functional_groups
        """
        try:
            import umap as _umap
        except ImportError:
            print("[EmbeddingUMAP] umap-learn not installed; skipping.")
            return

        _SPACES = [
            ("encoder_emb", "spectrum", "Spectrum (Encoder) Embeddings"),
            ("smiles_emb",  "smiles",   "SMILES (Decoder) Embeddings"),
        ]

        # Append CoCa projected spaces only when the model produced them
        _coca_available = any(e.get("coca_spectrum_emb") is not None for e in self.results)
        if _coca_available:
            _SPACES += [
                ("coca_spectrum_emb", "coca_spectrum", "CoCa Spectrum Latent"),
                ("coca_smiles_emb",   "coca_smiles",   "CoCa SMILES Latent"),
            ]

        for emb_key, space_tag, space_title in _SPACES:
            # Gather entries that have this embedding and a parseable SMILES
            embs, mols = [], []
            for entry in self.results:
                emb = entry.get(emb_key)
                if emb is None:
                    continue
                mol = Chem.MolFromSmiles(entry["target"])
                if mol is None:
                    continue
                embs.append(emb.numpy() if hasattr(emb, "numpy") else np.asarray(emb))
                mols.append(mol)

            if len(embs) < 10:
                print(f"[EmbeddingUMAP] {space_tag}: only {len(embs)} valid entries; skipping.")
                continue

            # Subsample to keep UMAP runtime bounded
            if len(embs) > _UMAP_SAMPLE_CAP:
                rng = np.random.default_rng(42)
                idx = rng.choice(len(embs), _UMAP_SAMPLE_CAP, replace=False)
                embs = [embs[i] for i in idx]
                mols = [mols[i] for i in idx]

            coords = _umap.UMAP(n_components=2, random_state=42, n_jobs=1).fit_transform(
                np.stack(embs)
            )

            # --- Plain scatter ---
            fig, ax = plt.subplots(figsize=(5, 4.5))
            ax.scatter(coords[:, 0], coords[:, 1], c="#aaaaaa", s=3, alpha=0.5, linewidths=0)
            ax.axis("off")
            ax.set_title(space_title, fontsize=10)
            plt.tight_layout()
            trainer.logger.experiment.log(
                {f"embedding/{space_tag}_umap_plain": wandb.Image(fig)}
            )
            plt.close(fig)

            # --- Per-FG 2×4 grid ---
            fg_names = list(_FG_QUERIES.keys())
            ncols, nrows = 4, 2
            fig, axs = plt.subplots(nrows=nrows, ncols=ncols,
                                     figsize=(ncols * 3.2, nrows * 3.0))
            axs = axs.flatten()

            for ax_i, fg_name in enumerate(fg_names):
                query = _FG_QUERIES[fg_name]
                colors = [
                    _FG_COLORS[fg_name] if mol.HasSubstructMatch(query) else _FG_COLORS["Other"]
                    for mol in mols
                ]
                axs[ax_i].scatter(
                    coords[:, 0], coords[:, 1],
                    c=colors, s=3, alpha=0.7, linewidths=0,
                )
                axs[ax_i].set_title(fg_name, fontsize=9)
                axs[ax_i].axis("off")

            for ax_i in range(len(fg_names), len(axs)):
                axs[ax_i].set_visible(False)

            plt.suptitle(f"{space_title} — Functional Group Structure", fontsize=10, y=1.01)
            plt.tight_layout()
            trainer.logger.experiment.log(
                {f"embedding/{space_tag}_umap_functional_groups": wandb.Image(fig)}
            )
            plt.close(fig)

            # Fragment-category and BRICS-class UMAPs — spectrum embedding spaces only
            if space_tag in ('spectrum', 'coca_spectrum'):
                # --- Fragment category UMAP (2×3 grid, last cell hidden) ---
                _fc_names = list(_FRAG_CAT_QUERIES.keys())
                fig, axs = plt.subplots(nrows=2, ncols=3,
                                         figsize=(3 * 3.2, 2 * 3.0))
                axs = axs.flatten()
                for ax_i, cat in enumerate(_fc_names):
                    q = _FRAG_CAT_QUERIES[cat]
                    colors = [
                        _FRAG_CAT_COLORS[cat]
                        if q is not None and mol.HasSubstructMatch(q)
                        else _FRAG_CAT_COLORS['Other']
                        for mol in mols
                    ]
                    axs[ax_i].scatter(coords[:, 0], coords[:, 1], c=colors,
                                      s=3, alpha=0.7, linewidths=0)
                    axs[ax_i].set_title(cat, fontsize=9)
                    axs[ax_i].axis('off')
                for ax_i in range(len(_fc_names), len(axs)):
                    axs[ax_i].set_visible(False)
                plt.suptitle(f"{space_title} — Fragment Categories", fontsize=10, y=1.01)
                plt.tight_layout()
                trainer.logger.experiment.log(
                    {f"embedding/{space_tag}_umap_frag_categories": wandb.Image(fig)}
                )
                plt.close(fig)

                # --- BRICS class UMAP (3×3 grid) ---
                fig, axs = plt.subplots(nrows=3, ncols=3,
                                         figsize=(3 * 3.2, 3 * 3.0))
                axs = axs.flatten()
                for ax_i, cls_name in enumerate(_BRICS_CLASS_ORDER):
                    if cls_name == 'Carbonyl (non-amide)':
                        flags = [
                            _BRICS_CARBONYL_PAT is not None
                            and mol.HasSubstructMatch(_BRICS_CARBONYL_PAT)
                            and not (
                                _BRICS_AMIDE_PAT is not None
                                and mol.HasSubstructMatch(_BRICS_AMIDE_PAT)
                            )
                            for mol in mols
                        ]
                    elif cls_name == 'Other':
                        flags = []
                        for mol in mols:
                            is_other = not any(
                                q is not None and mol.HasSubstructMatch(q)
                                for q in _BRICS_CLASS_QUERIES.values()
                            )
                            if is_other and _BRICS_CARBONYL_PAT is not None:
                                if mol.HasSubstructMatch(_BRICS_CARBONYL_PAT) and not (
                                    _BRICS_AMIDE_PAT is not None
                                    and mol.HasSubstructMatch(_BRICS_AMIDE_PAT)
                                ):
                                    is_other = False
                            flags.append(is_other)
                    else:
                        q = _BRICS_CLASS_QUERIES.get(cls_name)
                        flags = [q is not None and mol.HasSubstructMatch(q) for mol in mols]
                    colors = [
                        _BRICS_CLASS_COLORS[cls_name] if f else _BRICS_CLASS_COLORS['Other']
                        for f in flags
                    ]
                    axs[ax_i].scatter(coords[:, 0], coords[:, 1], c=colors,
                                      s=3, alpha=0.7, linewidths=0)
                    axs[ax_i].set_title(cls_name, fontsize=9)
                    axs[ax_i].axis('off')
                for ax_i in range(len(_BRICS_CLASS_ORDER), len(axs)):
                    axs[ax_i].set_visible(False)
                plt.suptitle(f"{space_title} — BRICS Structural Classes", fontsize=10, y=1.01)
                plt.tight_layout()
                trainer.logger.experiment.log(
                    {f"embedding/{space_tag}_umap_brics_classes": wandb.Image(fig)}
                )
                plt.close(fig)

        # --- CoCa joint overlay: spectrum + SMILES in the same UMAP, lines = matched pairs ---
        if not _coca_available:
            return

        spec_embs, smi_embs, joint_mols = [], [], []
        for entry in self.results:
            cs = entry.get("coca_spectrum_emb")
            cm = entry.get("coca_smiles_emb")
            if cs is None or cm is None:
                continue
            mol = Chem.MolFromSmiles(entry["target"])
            if mol is None:
                continue
            spec_embs.append(cs.numpy() if hasattr(cs, "numpy") else np.asarray(cs))
            smi_embs.append(cm.numpy()  if hasattr(cm, "numpy") else np.asarray(cm))
            joint_mols.append(mol)

        if len(spec_embs) < 10:
            return

        if len(spec_embs) > _UMAP_SAMPLE_CAP:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(spec_embs), _UMAP_SAMPLE_CAP, replace=False)
            spec_embs  = [spec_embs[i]  for i in idx]
            smi_embs   = [smi_embs[i]   for i in idx]
            joint_mols = [joint_mols[i] for i in idx]

        n = len(spec_embs)
        # Both point clouds live in the same coca_latent_dim space — fit UMAP jointly
        # so spectrum and SMILES points share the same coordinate system.
        combined = np.stack(spec_embs + smi_embs)  # [2N, latent_dim]
        coords   = _umap.UMAP(n_components=2, random_state=42, n_jobs=1).fit_transform(combined)
        spec_xy  = coords[:n]   # [N, 2]
        smi_xy   = coords[n:]   # [N, 2]

        fig, ax = plt.subplots(figsize=(6, 5.5))

        # Match lines drawn first so points sit on top
        for i in range(n):
            ax.plot(
                [spec_xy[i, 0], smi_xy[i, 0]],
                [spec_xy[i, 1], smi_xy[i, 1]],
                c="#cccccc", lw=0.4, alpha=0.4, zorder=1,
            )

        ax.scatter(spec_xy[:, 0], spec_xy[:, 1],
                   c="#2196F3", s=5, alpha=0.75, linewidths=0,
                   label="Spectrum", zorder=2)
        ax.scatter(smi_xy[:, 0], smi_xy[:, 1],
                   c="#F44336", s=5, alpha=0.75, linewidths=0,
                   label="SMILES", zorder=2)

        ax.axis("off")
        ax.legend(markerscale=2.5, frameon=False, fontsize=9, loc="lower right")
        ax.set_title(
            "CoCa Shared Latent — Spectrum vs SMILES\n"
            "Lines connect matched pairs  ·  shorter = better alignment",
            fontsize=9,
        )
        plt.tight_layout()
        trainer.logger.experiment.log({"embedding/coca_joint_umap": wandb.Image(fig)})
        plt.close(fig)

    def _corpus_augmented_ranks(self, S, pair_cos, base_ranks, target_smiles):
        """Rank of each true SMILES among the in-test set plus the external corpus.

        ``base_ranks[i]`` already counts in-test SMILES at least as similar to
        spectrum ``i`` as its own matched SMILES.  This adds the count of external
        gallery embeddings that clear the same per-query threshold ``pair_cos[i]``,
        excluding gallery entries that are canonical duplicates of ``target_i``
        (a stray copy of the answer must not count against its own rank).

        Computed in query chunks to bound the [chunk, G] similarity matrix.
        """
        D = torch.from_numpy(self._coca_gallery.embs).float()  # [G, latent_dim]

        # Canonicalise the gallery once (cached across the run), then the targets.
        if self._gallery_canon is None:
            self._gallery_canon = np.array(
                [canonical(s) or s for s in self._coca_gallery.smiles]
            )
        gallery_can = self._gallery_canon
        target_can = np.array([canonical(s) or s for s in target_smiles])

        N = S.shape[0]
        extra = torch.zeros(N, dtype=torch.float32)
        chunk = 128
        for a in range(0, N, chunk):
            b = min(a + chunk, N)
            sim_SD = S[a:b] @ D.T                          # [c, G]
            ge = sim_SD >= pair_cos[a:b].unsqueeze(1)      # [c, G] bool
            cnt = ge.sum(dim=1).float()                    # [c]
            for r, i in enumerate(range(a, b)):
                dup_idx = np.nonzero(gallery_can == target_can[i])[0]
                if dup_idx.size:
                    cnt[r] -= ge[r, torch.from_numpy(dup_idx)].sum().float()
            extra[a:b] = cnt
        return base_ranks + extra

    @staticmethod
    def _mol_props(smi: str) -> dict | None:
        """Return formula, exact MW, heavy-atom count, and degree of unsaturation.

        Returns None for invalid SMILES.
        DoU = (2C + 2 + N - H - F - Cl - Br - I) / 2
        """
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        mol_h = Chem.AddHs(mol)
        cnt: dict[int, int] = {}
        for atom in mol_h.GetAtoms():
            n = atom.GetAtomicNum()
            cnt[n] = cnt.get(n, 0) + 1
        C = cnt.get(6, 0);  N = cnt.get(7, 0);  H = cnt.get(1, 0)
        X = cnt.get(9, 0) + cnt.get(17, 0) + cnt.get(35, 0) + cnt.get(53, 0)
        return {
            "formula": rdMolDescriptors.CalcMolFormula(mol_h),
            "mw":      Descriptors.ExactMolWt(mol),
            "ha":      mol.GetNumHeavyAtoms(),
            "dou":     (2 * C + 2 + N - H - X) / 2.0,
        }
        