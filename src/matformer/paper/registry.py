"""What the paper reports and which training jobs produce it.

An *arm* is one model configuration (conf/experiment/<arm>.yaml). Per seed it expands into jobs:

    pre:<arm>:s<k>        IBM-MD pretraining                          (+stage=pretrain)
    ibm:<arm>:s<k>        full IBM-MD test of the pretrained model     (+stage=ibm_test,  needs pre)
    ft<_v>:<arm>:s<k>     NIST fine-tune, variant v ("" = standard)    (+stage=finetune,  needs pre)
    b10<_v>:<arm>:s<k>    NIST test at beam width 10 of that fine-tune (+stage=nist_test, needs ft)
    scratch:<arm>:s<k>    NIST training without pretraining            (+stage=scratch)
    b10_scratch:<arm>:s<k>

The NIST numbers in the paper are from the beam-10 test (b10*); the fine-tune's own test decodes at beam 50
(the beam-50 rows of the ESI). Baselines (Alberts et al. 2024 / 2025) run their own pipelines
(matformer.baselines.alberts) and are jobs of kind "baseline".

TABLES lists every reported cell with the job whose predictions it is computed from, so a reproduction can be
checked cell by cell (`python -m matformer.paper tables`).
"""
from __future__ import annotations

from dataclasses import dataclass, field

SEEDS = (1, 2, 3)


@dataclass(frozen=True)
class Arm:
    experiment: str                       # conf/experiment/<experiment>.yaml
    title: str
    finetunes: tuple[str, ...] = ("",)    # NIST fine-tune variants (conf/variant/<v>.yaml)
    pretrain_variant: str | None = None   # data variant applied to the IBM-MD pretraining only
    pretrain: bool = True                 # False: NIST-only arm (scratch)
    seeds: tuple[int, ...] = SEEDS
    variants: tuple[str, ...] = ()        # variants applied to every stage of the arm
    pretrain_only: bool = False           # screens read the pretraining run's own (subset) test
    b10: bool = True                      # add the beam-10 NIST test (the screens report their own beam-50 test)
    screen: bool = False                  # reduced-budget screen (ESI); only run when selected explicitly


ARMS: dict[str, Arm] = {
    # main tables
    "full_cw01": Arm("full_cw01", "Full model, lambda = 0.1 (headline)"),
    "nofusion_cw01": Arm("nofusion_cw01", "No encoder layer fusion, lambda = 0.1"),
    "full_formula": Arm("full_formula", "Full model + formula input, lambda = 0.1"),
    "dense_formula": Arm("dense_formula", "Dense decoder, no fusion, formula input, lambda = 0.1"),
    "full": Arm("full", "Full model, lambda = 1", finetunes=("", "noaug", "scaffold", "theiraug")),
    "nococa": Arm("nococa", "Full model, lambda = 0"),
    "nofusion": Arm("nofusion", "No fusion, lambda = 1"),
    "nofusion_ce": Arm("nofusion_ce", "No fusion, lambda = 0"),
    "dense": Arm("dense", "Dense decoder, no fusion, lambda = 1 (baseline)", finetunes=("", "scaffold")),
    "dense_fusion": Arm("dense_fusion", "Dense decoder + fusion, lambda = 1 (- fMoE)"),
    "dense_ce": Arm("dense_ce", "Dense decoder, no fusion, lambda = 0"),
    "dense_fusion_ce": Arm("dense_fusion_ce", "Dense decoder + fusion, lambda = 0"),
    "fu_mean": Arm("fu_mean", "Fusion: uniform mean, lambda = 1"),
    "fu_gate": Arm("fu_gate", "Fusion: softmax gate (LCS), lambda = 1"),
    "full_l0": Arm("full_l0", "Full model, lambda = 1, lambda_I = 0"),
    # ESI
    "full_theiraug": Arm("full", "Full model, lambda = 1, pretrained with the augmentation of Alberts 2025",
                         finetunes=("", "theiraug"), pretrain_variant="theiraug_pretrain"),
    "dense_ce_learned": Arm("dense_ce_learned", "Plain backbone, learned absolute positions"),
    "dense_ce_sin": Arm("dense_ce_sin", "Plain backbone, sinusoidal positions (does not train)"),
    "scratch_full": Arm("full", "Full model, lambda = 1, NIST only (- IBM-MD pretraining)", pretrain=False),
    # ESI screens (reduced budget). Depth / fusion: 15% of IBM-MD, test on 2,048 IBM-MD molecules
    **{f"screen_depth_e{d}_{f}": Arm(exp, f"Depth screen: {d} encoder layers, fusion {f}", pretrain_only=True,
                                     pretrain_variant="ibm15", variants=("depth8",) if d == 8 else (), screen=True)
       for d in (6, 8) for f, exp in (("none", "nofusion"), ("losn", "fu_losn"), ("choquet", "full"))},
    # decoder operators, NIST from scratch (3-layer encoder, LOSN fusion, lambda = 1)
    **{f"screen_dec_{op}": Arm(f"screen_dec_{op}", f"Decoder screen: {op}", pretrain=False, b10=False, screen=True)
       for op in ("dense", "sum", "losn", "losn_gs", "elos", "chimp", "chimp_id", "softmax")},
    # position encoding / patch width and fusion x decoder under CE only, NIST from scratch
    **{f"screen_nist_{n}": Arm(exp, f"NIST-only screen: {t}", pretrain=False, b10=False, variants=v, screen=True)
       for n, exp, t, v in (("rope", "dense_ce", "plain backbone, RoPE, patch width 75", ()),
                            ("learned", "dense_ce_learned", "learned absolute positions", ()),
                            ("sin", "dense_ce_sin", "sinusoidal positions", ()),
                            ("patch25", "dense_ce", "patch width 25", ("patch25",)),
                            ("patch150", "dense_ce", "patch width 150", ("patch150",)),
                            ("fusion", "nococa", "fMoE decoder + Choquet fusion, lambda = 0", ()),
                            ("nofusion", "nofusion_ce", "fMoE decoder, no fusion, lambda = 0", ()),
                            ("dense_fusion", "dense_fusion_ce", "dense decoder + Choquet fusion, lambda = 0", ()))},
}

# Baseline pipelines (their code on our splits). `setup` lists one-off preparation steps (see
# baselines/alberts/README.md); `cmd` is the job entry point.
MMA = "python -m matformer.baselines.alberts.run_mma --tag full"
BASELINES: dict[str, dict] = {
    # seed 1 ran first with their default test (a random 10,000 of the 31,679 IBM-MD test spectra; NIST complete);
    # seeds 2-3 test on all IBM-MD test spectra
    "alberts2025:s1": dict(title="Alberts et al. 2025, their protocol", cmd=f"{MMA}",
                           note="IBM-MD test: random 10,000 of 31,679 (their default)"),
    **{f"alberts2025:s{s}": dict(title="Alberts et al. 2025, their protocol", cmd=f"{MMA} --seed {s} --test-max 0")
       for s in (2, 3)},
    **{f"alberts2025_ouraug:s{s}": dict(title="Alberts et al. 2025, our protocol",
                                         cmd=f"{MMA} --aug ours --seed {s} --test-max 0") for s in SEEDS},
    "alberts2025_scaffold:s1": dict(title="Alberts et al. 2025, scaffold split",
                                    cmd=f"{MMA} --nist-tag nist_scaffold"),
    "alberts2024:s1": dict(title="Alberts et al. 2024, spectrum only",
                           cmd="python -m matformer.baselines.alberts.run_pipeline --variant noformula --reselect-top1"),
    "alberts2024_formula:s1": dict(title="Alberts et al. 2024, + formula",
                                   cmd="python -m matformer.baselines.alberts.run_pipeline --variant formula --reselect-top1"),
}


@dataclass(frozen=True)
class Row:
    label: str
    ibm: str | None = None     # job prefix whose predictions give the IBM-MD columns, e.g. "ibm:full_cw01"
    nist: str | None = None    # job prefix for the NIST columns, e.g. "b10:full_cw01"
    paper: dict = field(default_factory=dict)  # published values: {"ibm_top1": 38.0, "nist_top1": 43.0, ...}
    note: str = ""
    beam: int = 10             # candidates scored: the first `beam` hypotheses (10, or 50 for beam-50 decodes)


# Main-text and ESI tables built from training runs. Values are the published ones (mean over seeds, %).
TABLES: dict[str, list[Row]] = {
    "table1_comparison": [
        Row("Alberts 2024 (spectrum only)", "baseline_ibm:alberts2024", "baseline:alberts2024",
            dict(ibm_top1=20.3, ibm_top5=39.6, ibm_top10=45.9, nist_top1=19.1, nist_top5=36.9, nist_top10=43.3)),
        Row("Alberts 2025, their protocol", "baseline_ibm:alberts2025", "baseline:alberts2025",
            dict(ibm_top1=37.0, ibm_top5=54.1, ibm_top10=55.4, nist_top1=29.0, nist_top5=48.0, nist_top10=48.9)),
        Row("Alberts 2025, our protocol", "baseline_ibm:alberts2025_ouraug", "baseline:alberts2025_ouraug",
            dict(ibm_top1=37.8, ibm_top5=59.2, ibm_top10=65.7, nist_top1=32.4, nist_top5=52.8, nist_top10=54.8)),
        Row("Ours, no encoder layer fusion", "ibm:nofusion_cw01", "b10:nofusion_cw01",
            dict(ibm_top1=40.2, ibm_top5=63.6, ibm_top10=70.6, nist_top1=41.6, nist_top5=61.5, nist_top10=62.1)),
        Row("Ours, full", "ibm:full_cw01", "b10:full_cw01",
            dict(ibm_top1=38.0, ibm_top5=61.3, ibm_top10=68.5, nist_top1=43.0, nist_top5=65.6, nist_top10=66.6)),
        Row("Ours, full + re-ranking", None, "rerank:full_cw01",
            dict(nist_top1=47.1, nist_top5=65.9, nist_top10=66.6),
            "post-processing of the b10:full_cw01 candidates (scripts/eval/rerank_*)"),
        Row("Alberts 2024 + formula", "baseline_ibm:alberts2024_formula", "baseline:alberts2024_formula",
            dict(ibm_top1=35.9, ibm_top5=62.4, ibm_top10=69.2, nist_top1=32.2, nist_top5=66.5, nist_top10=70.4)),
        Row("Ours, full + formula", "ibm:full_formula", "b10:full_formula",
            dict(ibm_top1=51.3, ibm_top5=75.6, ibm_top10=81.5, nist_top1=61.2, nist_top5=83.8, nist_top10=84.7)),
    ],
    "table2_components": [
        Row("Full model (lambda = 0.1)", "ibm:full_cw01", "b10:full_cw01",
            dict(ibm_top1=38.0, nist_top1=43.0, nist_top5=65.6, nist_top10=66.6)),
        Row("lambda = 1", "ibm:full", "b10:full", dict(ibm_top1=33.6, nist_top1=43.9, nist_top5=68.2, nist_top10=69.9)),
        Row("lambda = 0", "ibm:nococa", "b10:nococa", dict(ibm_top1=38.5, nist_top1=43.1, nist_top5=64.8, nist_top10=65.7)),
        Row("- encoder layer fusion", "ibm:nofusion_cw01", "b10:nofusion_cw01",
            dict(ibm_top1=40.2, nist_top1=41.6, nist_top5=61.5, nist_top10=62.1)),
        Row("- fMoE (dense FFN decoder), lambda = 1", "ibm:dense_fusion", "b10:dense_fusion",
            dict(ibm_top1=33.4, nist_top1=43.0, nist_top5=65.8, nist_top10=67.5)),
        Row("- SMILES augmentation, lambda = 1", None, "b10_noaug:full", dict(nist_top1=27.7, nist_top5=51.4, nist_top10=60.5)),
        Row("- IBM-MD pretraining, lambda = 1", None, "b10_scratch:scratch_full",
            dict(nist_top1=29.0, nist_top5=51.0, nist_top10=52.4)),
    ],
    "table3_fusion": [
        Row("lambda = 1, none", "ibm:nofusion", "b10:nofusion", dict(ibm_top1=30.3, nist_top1=35.5)),
        Row("lambda = 1, uniform mean", "ibm:fu_mean", "b10:fu_mean", dict(ibm_top1=33.6, nist_top1=41.8)),
        Row("lambda = 1, gate LCS", "ibm:fu_gate", "b10:fu_gate", dict(ibm_top1=34.0, nist_top1=42.2)),
        Row("lambda = 1, Choquet (id), lambda_I = 0.01", "ibm:full", "b10:full", dict(ibm_top1=33.6, nist_top1=43.9)),
        Row("lambda = 1, Choquet (id), lambda_I = 0", "ibm:full_l0", "b10:full_l0", dict(ibm_top1=33.2, nist_top1=45.4)),
        Row("lambda = 0.1, none", "ibm:nofusion_cw01", "b10:nofusion_cw01", dict(ibm_top1=40.2, nist_top1=41.6)),
        Row("lambda = 0.1, Choquet (id)", "ibm:full_cw01", "b10:full_cw01", dict(ibm_top1=38.0, nist_top1=43.0)),
        Row("lambda = 0, none", "ibm:nofusion_ce", "b10:nofusion_ce", dict(ibm_top1=40.6, nist_top1=40.9)),
        Row("lambda = 0, Choquet (id)", "ibm:nococa", "b10:nococa", dict(ibm_top1=38.5, nist_top1=43.1)),
        Row("lambda = 0, no fMoE, none", "ibm:dense_ce", "b10:dense_ce", dict(ibm_top1=40.0, nist_top1=40.5)),
        Row("lambda = 0, no fMoE, Choquet (id)", "ibm:dense_fusion_ce", "b10:dense_fusion_ce",
            dict(ibm_top1=38.9, nist_top1=43.2)),
    ],
    "table4_similarity": [
        Row("Alberts 2024", None, "baseline:alberts2024", dict(nist_top1=19.1)),
        Row("Alberts 2025", None, "baseline:alberts2025", dict(nist_top1=29.0)),
        Row("Ours, baseline", None, "b10:dense", dict(nist_top1=37.5)),
        Row("Ours, full", None, "b10:full_cw01", dict(nist_top1=43.0)),
        Row("Alberts 2024 + formula", None, "baseline:alberts2024_formula", dict(nist_top1=32.2)),
        Row("Ours, baseline + formula", None, "b10:dense_formula", dict(nist_top1=61.9)),
        Row("Ours, full + formula", None, "b10:full_formula", dict(nist_top1=61.2)),
    ],
    "esi_scaffold": [
        Row("Ours, full (lambda = 1)", None, "b10_scaffold:full", dict(nist_top1=0.3)),
        Row("Ours, baseline (lambda = 1)", None, "b10_scaffold:dense", dict(nist_top1=0.9)),
        Row("Alberts 2025, their protocol", None, "baseline:alberts2025_scaffold", dict(nist_top1=0.0)),
    ],
    "esi_position_encoding": [
        Row("RoPE (plain backbone)", "ibm:dense_ce", None, dict(ibm_top1=40.0)),
        Row("learned absolute positions", "ibm:dense_ce_learned", None, dict(ibm_top1=34.6)),
    ],
    "esi_depth_screen": [
        Row(f"{d} layers, {lab}", f"pre:screen_depth_e{d}_{f}", None, dict(ibm_top1=v1, ibm_top5=v5, ibm_top10=v10),
            "test: 2,048 IBM-MD molecules (8 batches), the pretraining run's own test")
        for d, f, lab, v1, v5, v10 in ((6, "none", "none", 5.33, 14.4, 19.1), (6, "losn", "induced LOSN", 6.00, 15.7, 20.7),
                                       (6, "choquet", "Choquet (id)", 6.27, 16.2, 21.3), (8, "none", "none", 5.13, 13.8, 19.0),
                                       (8, "losn", "induced LOSN", 6.20, 14.8, 19.8),
                                       (8, "choquet", "Choquet (id)", 6.07, 15.5, 20.8))
    ],
    "esi_decoder_screen": [
        Row(lab, None, f"scratch:screen_dec_{op}", dict(nist_top1=v1, nist_top5=v5, nist_top10=v10), "beam 50", beam=50)
        for op, lab, v1, v5, v10 in (("dense", "Dense FFN", 14.3, 38.8, 48.6), ("sum", "Unweighted sum", 21.9, 46.7, 53.3),
                                     ("losn", "Induced LOSN", 16.4, 41.7, 49.7),
                                     ("losn_gs", "Induced LOSN, gate-scaled", 14.9, 36.7, 46.7),
                                     ("elos", "ELOS", 13.7, 35.7, 46.5), ("chimp", "Choquet, rank slots", 17.5, 40.3, 49.0),
                                     ("chimp_id", "Choquet, identity-indexed", 18.6, 45.5, 52.9),
                                     ("softmax", "LCS (router softmax)", 14.2, 40.0, 49.7))
    ],
    "esi_nist_screens": [
        Row("PE: RoPE, patch 75", None, "scratch:screen_nist_rope", dict(nist_top1=28.1), beam=50),
        Row("PE: learned absolute", None, "scratch:screen_nist_learned", dict(nist_top1=14.1), beam=50),
        Row("PE: sinusoidal", None, "scratch:screen_nist_sin", dict(nist_top1=11.2), beam=50),
        Row("PE: RoPE, patch 150", None, "scratch:screen_nist_patch150", dict(nist_top1=27.9), beam=50),
        Row("PE: RoPE, patch 25", None, "scratch:screen_nist_patch25", dict(nist_top1=24.2), beam=50),
        Row("lambda = 0: fMoE + fusion", None, "scratch:screen_nist_fusion", beam=50),
        Row("lambda = 0: fMoE, no fusion", None, "scratch:screen_nist_nofusion", beam=50),
        Row("lambda = 0: dense + fusion", None, "scratch:screen_nist_dense_fusion", beam=50),
        Row("lambda = 0: dense, no fusion", None, "scratch:screen_nist_rope", beam=50),
    ],
    "esi_augmentation": [
        Row("Full (lambda = 1), our augmentation", None, "b10:full"),
        Row("Full, their fine-tuning augmentation", None, "ft_theiraug:full", beam=50),
        Row("Full, their pretraining + fine-tuning augmentation", None, "ft_theiraug:full_theiraug", beam=50),
        Row("Full, their pretraining, our fine-tuning augmentation", None, "ft:full_theiraug", beam=50),
    ],
}


def jobs(arms=None, seeds=None, baselines=True, screens=False) -> dict[str, dict]:
    """The dependency graph: job id -> {stage, experiment, variants, deps, seed} or {cmd} for baselines.
    Screens are included when named in `arms` or with screens=True."""
    out: dict[str, dict] = {}
    for name, arm in ARMS.items():
        if (arms and name not in arms) or (arm.screen and not screens and not (arms and name in arms)):
            continue
        for s in arm.seeds:
            if seeds and s not in seeds:
                continue
            base = dict(experiment=arm.experiment, seed=s, arm=name)
            common = list(arm.variants)
            if not arm.pretrain:
                out[f"scratch:{name}:s{s}"] = dict(base, stage="scratch", variants=common, deps=[])
                if arm.b10:
                    out[f"b10_scratch:{name}:s{s}"] = dict(base, stage="nist_test", variants=common,
                                                           deps=[f"scratch:{name}:s{s}"], ckpt_from=f"scratch:{name}:s{s}")
                continue
            pre = f"pre:{name}:s{s}"
            out[pre] = dict(base, stage="pretrain", deps=[],
                            variants=common + ([arm.pretrain_variant] if arm.pretrain_variant else []))
            if arm.pretrain_only:
                continue
            out[f"ibm:{name}:s{s}"] = dict(base, stage="ibm_test", variants=common, deps=[pre], ckpt_from=pre)
            for v in arm.finetunes:
                tag = f"_{v}" if v else ""
                ft = f"ft{tag}:{name}:s{s}"
                out[ft] = dict(base, stage="finetune", variants=common + ([v] if v else []), deps=[pre], ckpt_from=pre)
                if arm.b10:
                    out[f"b10{tag}:{name}:s{s}"] = dict(base, stage="nist_test", variants=common + ([v] if v else []),
                                                        deps=[ft], ckpt_from=ft)
    if baselines and not arms:
        for jid, b in BASELINES.items():
            name, seed = jid.split(":")
            if seeds and int(seed[1:]) not in seeds:
                continue
            out[f"baseline:{jid}"] = dict(cmd=b["cmd"], deps=[], seed=int(seed[1:]), arm=name)
    return out


def table_arms(table: str) -> set[str]:
    """Arms (and baselines) a table needs."""
    need = set()
    for row in TABLES[table]:
        for src in (row.ibm, row.nist):
            if src:
                need.add(src.split(":")[1])
    return need
