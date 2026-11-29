from pytorch_lightning.callbacks import Callback
import wandb
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, MACCSkeys
import numpy as np
from functools import lru_cache
from itertools import combinations
import umap

from matformer.utils.smiles_analysis import draw_2d_structure

_FP_METHODS: dict[str, callable] = {
    "morgan": lambda m: AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048),
    "maccs":  lambda m: MACCSkeys.GenMACCSKeys(m),
    "rdkit":  lambda m: Chem.RDKFingerprint(m),
}


@lru_cache(maxsize=200_000)
def _fingerprints(smiles: str) -> dict | None:
    """All _FP_METHODS fingerprints of a SMILES (None if unparsable); cached because the test-end
    metrics compare the same targets and candidates many times."""
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    return {name: fn(m) for name, fn in _FP_METHODS.items()}


class BaseSmilesLogger(Callback):
    """Defining general functionality for Smiles Loggers"""
    def __init__(self):
        super().__init__()

    def _get_tanimoto(self, s1, s2):
        """Calculates structural similarity (Morgan/ECFP4) between 0 and 1."""
        try:
            f1, f2 = _fingerprints(s1), _fingerprints(s2)
            if f1 is None or f2 is None: return 0.0
            return DataStructs.TanimotoSimilarity(f1["morgan"], f2["morgan"])
        except:
            return 0.0

    def _get_tanimoto_multi(self, s1: str, s2: str) -> dict[str, float]:
        """Tanimoto similarity under all fingerprint methods in _FP_METHODS."""
        try:
            f1, f2 = _fingerprints(s1), _fingerprints(s2)
            if f1 is None or f2 is None:
                return {k: 0.0 for k in _FP_METHODS}
            return {name: DataStructs.TanimotoSimilarity(f1[name], f2[name]) for name in _FP_METHODS}
        except:
            return {k: 0.0 for k in _FP_METHODS}
        
    def _calculate_internal_diversity(self, smiles_list):
        """Calculates IntDiv for a list of SMILES (idea is a list of n beams from beam search decoding)"""
        fps = [f["morgan"] for f in map(_fingerprints, smiles_list) if f is not None]
        if len(fps) < 2:
            return 0.0
        
        # Calculate all pairwise similarities
        similarities = []
        for fp1, fp2 in combinations(fps, 2):
            similarities.append(DataStructs.TanimotoSimilarity(fp1, fp2))
        
        # IntDiv = 1 - AvgSimilarity
        return 1.0 - np.mean(similarities)
    
    def log_smiles_umap(self, trainer, pl_module, results_subset):
        all_smiles = []
        all_tanimoto = []
        all_sample_ids = []
        all_beam_ranks = []
        
        # flatten for processing
        for i, entry in enumerate(results_subset):
            target = entry["target"]
            for rank, pred in enumerate(entry["preds"]):
                if Chem.MolFromSmiles(pred):
                    all_smiles.append(pred)
                    all_sample_ids.append(i)
                    all_beam_ranks.append(rank + 1)
                    all_tanimoto.append(self._get_tanimoto(target, pred))
                
        # compute UMAP coords
        mols = [Chem.MolFromSmiles(s) for s in all_smiles if Chem.MolFromSmiles(s)]
        fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in mols]
        if not fps:
            print("Warning: No valid molecules found for UMAP.")
            return
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric='jaccard')
        embedding = reducer.fit_transform(np.array(fps))
        
        cols = [
            "x", "y", "Sample_ID", "Beam_Rank", "Tanimoto_to_Target", "SMILES", "Structure"
        ]
        table = wandb.Table(columns=cols)
        
        for (x, y), s_id, rank, tanimoto, smiles in zip(
                embedding, all_sample_ids, all_beam_ranks, all_tanimoto, all_smiles
            ):
                table.add_data(
                    float(x), 
                    float(y),
                    s_id,
                    rank,
                    tanimoto,
                    smiles,
                    draw_2d_structure(smiles)
                )
            
        trainer.logger.experiment.log({"umap_chemical_space": table})