"""Fragment-level error analysis from saved test predictions (tables + figures).

Each ``--model`` is a name and one or more prediction sources (seeds), pooled:

  path/to/test_predictions.parquet | path/to/run_dir     local files
  wandb:<run_id>                                          W&B artifact predictions-<run_id>
  queue:<prefix>                                          every finished seed of a queue job,
                                                          e.g. queue:nist:full -> nist:full:s1,...

  python -m matformer.scripts.eval.fragment_report \\
      --model "Full=queue:nist:full" --model "Dense=queue:nist:dense" \\
      --split splits/nist_random.csv --pretrain-split splits/ibm_md_excl_nist.csv.gz \\
      --brics --out results/fragments

Runs that are still training are simply missing from ``queue:`` until they finish, so the
report can be re-run as seeds arrive (downloads and fragmentations are cached).

Outputs (``--out``)
  summary.json                     overall metrics per model (+ seeds), paired deltas
  fragments_<model>.csv            per fragment type: support, top-1 recall/precision, CIs,
                                   oracle recall, training support, trend, flag
  classes_<model>.csv              per sp3 class micro P/R/F1 (+ brics_classes_<model>.csv)
  samples_<model>_<run>.csv        per test spectrum: recall/precision/F1, error category
  compare_<A>_vs_<B>.csv           per fragment top-1 recall difference, paired CI
  swaps_<model>.csv                single-fragment substitutions
  fig_fragments_main.pdf           A: miss rate vs training support, B: error composition,
                                   C: per-fragment comparison of the two --compare models
  fig_fragments_classes.pdf, fig_fragments_oracle.pdf, fig_fragments_incorrect.pdf,
  fig_fragments_swaps.pdf, fig_fragments_pretrain.pdf, fig_brics_classes.pdf   (ESI)
  tab_fragments.tex                LaTeX rows for the hardest well-supported fragments
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter

import numpy as np
import pandas as pd

from matformer.evaluation import fragment_plots as fp
from matformer.evaluation import fragments as fr

QUEUE_STATE = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "kube", "ray",
                           "queue", "revision_state.json")


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def resolve_sources(spec: str, args) -> list[tuple[str, str]]:
    """Expand one source spec into (run label, local predictions path) pairs."""
    if spec.startswith("queue:"):
        prefix = spec[len("queue:"):]
        with open(args.queue_state) as f:
            st = json.load(f)
        keys = sorted(k for k in st if re.fullmatch(re.escape(prefix) + r":s\d+", k))
        done = [(k, st[k]["run_id"]) for k in keys if st[k].get("status") == "done" and st[k].get("run_id")]
        skipped = [k for k in keys if (k, st[k].get("run_id")) not in done]
        if skipped:
            print(f"[queue] {prefix}: not finished yet: {', '.join(skipped)}")
        return [x for k, rid in done for x in resolve_sources(f"wandb:{rid}", args)]
    if spec.startswith("wandb:"):
        rid = spec[len("wandb:"):]
        dest = os.path.join(args.cache_dir, "predictions", rid)
        if not os.path.exists(os.path.join(dest, "test_predictions.parquet")):
            if args.wandb_base_url:
                os.environ.setdefault("WANDB_BASE_URL", args.wandb_base_url)
            import wandb
            api = wandb.Api()
            api.artifact(f"{args.wandb_project}/predictions-{rid}:latest").download(root=dest)
        return [(rid, dest)]
    return [(os.path.basename(os.path.dirname(spec)) if spec.endswith(".parquet") else
             os.path.basename(spec.rstrip("/")), spec)]


def cached_support(path: str, cache: fr.FragmentCache, cache_dir: str) -> Counter:
    """Training support of a split manifest, cached by file size and mtime."""
    st = os.stat(path)
    key = _slug(f"{os.path.abspath(path)}_{st.st_size}_{int(st.st_mtime)}_{fr.FRAGMENTER_VERSION[cache.name]}")
    fn = os.path.join(cache_dir, f"support_{key}.json")
    if os.path.exists(fn):
        with open(fn) as fh:
            return Counter({tuple(json.loads(k)): v for k, v in json.load(fh).items()})
    cnt = fr.training_support(split_smiles(path, "train"), cache)
    os.makedirs(cache_dir, exist_ok=True)
    with open(fn, "w") as fh:
        json.dump({json.dumps(list(k)): v for k, v in cnt.items()}, fh)
    return cnt


def split_smiles(path: str, part: str):
    d = pd.read_csv(path, usecols=["smiles", "split"])
    return d.loc[d.split == part, "smiles"].tolist()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", action="append", required=True, metavar="NAME=SRC[,SRC...]")
    p.add_argument("--split", required=True, help="split manifest of the test set (train support, test check)")
    p.add_argument("--pretrain-split", help="pretraining manifest (IBM-MD) for pretraining support")
    p.add_argument("--compare", nargs=2, metavar=("A", "B"), help="models for panel C (default: first two)")
    p.add_argument("--reference", help="model for panel A (default: first)")
    p.add_argument("--brics", action="store_true", help="also compute BRICS (ESI)")
    p.add_argument("--legacy-sp3", action="store_true",
                   help="use the engine default enforce_exactly_one=True (submitted figure); drops motifs")
    p.add_argument("--k", type=int, default=10, help="candidates for oracle recall")
    p.add_argument("--beams", type=int, default=50)
    p.add_argument("--min-mol", type=int, default=3, help="min test molecules to plot a fragment")
    p.add_argument("--n-label", type=int, default=6, help="flagged fragments drawn in panel A")
    p.add_argument("--n-compare", type=int, default=14, help="fragments in panel C")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--no-draw", action="store_true", help="text labels instead of structures")
    p.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    p.add_argument("--cache-dir", default=os.path.expanduser("~/.cache/matformer/fragments"))
    p.add_argument("--queue-state", default=os.path.abspath(QUEUE_STATE))
    p.add_argument("--wandb-project", default="ethanmick-research/smiles-revision-main")
    p.add_argument("--wandb-base-url", default="https://api.wandb.ai")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    models: dict[str, list[tuple[str, str]]] = {}
    for m in args.model:
        name, srcs = m.split("=", 1)
        runs = [x for s in srcs.split(",") for x in resolve_sources(s.strip(), args)]
        if runs:
            models[name] = runs
        else:
            print(f"[skip] {name}: no finished runs")
    if not models:
        raise SystemExit("no predictions found")
    names = list(models)

    fragmenters = ["sp3"] + (["brics"] if args.brics else [])
    caches = {f: fr.FragmentCache("sp3_legacy" if f == "sp3" and args.legacy_sp3 else f,
                                  args.cache_dir, n_jobs=args.jobs) for f in fragmenters}

    split = pd.read_csv(args.split, usecols=["smiles", "split"])
    test_std = {fr.std_smiles(s) for s in split.loc[split.split == "test", "smiles"]}
    support = {"nist_train": cached_support(args.split, caches["sp3"], args.cache_dir)}
    if args.pretrain_split:
        support["pretrain"] = cached_support(args.pretrain_split, caches["sp3"], args.cache_dir)

    preds = {n: [(rid, fr.load_predictions(path)) for rid, path in runs] for n, runs in models.items()}
    n_test = {len(p) for runs in preds.values() for _, p in runs}
    if len(n_test) != 1:
        raise SystemExit(f"models have different test-set sizes: {n_test}")
    N = n_test.pop()
    W = fr.bootstrap_weights(N, args.n_boot)

    summary = {"n_test": N, "models": {n: [rid for rid, _ in r] for n, r in models.items()},
               "fragmenters": {f: fr.FRAGMENTER_VERSION[caches[f].name] for f in fragmenters}, "sp3": {}, "brics": {}}
    res = {f: {} for f in fragmenters}
    for f in fragmenters:
        for n in names:
            rfs = [fr.run_fragments(pdf, caches[f], rid, k=args.k, beams=args.beams) for rid, pdf in preds[n]]
            outside = sum(s not in test_std for s in rfs[0].target_std)
            if outside:
                print(f"[warn] {n}: {outside}/{N} targets are not in the test split of {args.split}")
            M = fr.fragment_matrices(rfs, k=args.k)
            samples = [fr.sample_table(r) for r in rfs]
            ov = fr.overall_summary(M, samples, W)
            res[f][n] = dict(runs=rfs, M=M, samples=samples)
            summary[f][n] = ov
            if f == "sp3":
                ft = fr.fragment_table(M, W, support)
                for col in [c for c in ft if c.startswith("n_") and c.endswith("_mol") and c != "n_test_mol"]:
                    beta, tmp = fr.fit_frequency_model(ft, col, M.n_seeds)
                    key = col[2:-4]
                    ft[f"expected_recall_{key}"] = tmp.expected_recall
                    ft[f"flag_{key}"] = tmp.flag
                    summary[f][n][f"trend_{key}"] = {"intercept": beta[0], "slope_per_log10": beta[1]}
                    res[f][n][f"trend_{key}"] = tuple(beta)
                ft["recall_wilson_lo"], ft["recall_wilson_hi"] = fr.wilson(ft.recall_top1, ft.n_test_inst)
                ft = ft.sort_values(["n_test_inst", "recall_top1"], ascending=[False, True])
                ft.to_csv(os.path.join(args.out, f"fragments_{_slug(n)}.csv"), index=False)
                res[f][n]["ft"] = ft
                lt = fr.label_table(M, W)
                lt.to_csv(os.path.join(args.out, f"classes_{_slug(n)}.csv"), index=False)
                res[f][n]["lt"] = lt
                for r, s in zip(rfs, samples):
                    s.to_csv(os.path.join(args.out, f"samples_{_slug(n)}_{r.name}.csv"), index=False)
                sw = Counter()
                for r in rfs:
                    sw.update(fr.swap_pairs(r))
                swd = pd.DataFrame([{"missed": a[0], "missed_label": a[1], "predicted": b[0],
                                     "predicted_label": b[1], "count": c, "count_per_seed": c / len(rfs)}
                                    for (a, b), c in sw.most_common()])
                swd.to_csv(os.path.join(args.out, f"swaps_{_slug(n)}.csv"), index=False)
                res[f][n]["swaps"] = swd
            else:
                from matformer.utils.brics_analysis import classify_brics_fragment
                lt = fr.label_table(M, W, label_of=lambda k: classify_brics_fragment(k[0]))
                lt.to_csv(os.path.join(args.out, f"brics_classes_{_slug(n)}.csv"), index=False)
                res[f][n]["lt"] = lt

    # paired comparison
    pair = args.compare or (names[:2] if len(names) > 1 else None)
    cmp = None
    if pair:
        a, b = pair
        cmp = fr.compare_fragments(res["sp3"][a]["M"], res["sp3"][b]["M"], W, min_mol=args.min_mol)
        cmp.to_csv(os.path.join(args.out, f"compare_{_slug(a)}_vs_{_slug(b)}.csv"), index=False)
        summary["sp3"][f"delta_{a}_to_{b}"] = fr.overall_delta(res["sp3"][a]["M"], res["sp3"][b]["M"], W)

    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=lambda x: x.item() if hasattr(x, "item") else float(x))

    # ---------------- figures ----------------
    ref = args.reference or names[0]
    ft = res["sp3"][ref]["ft"].copy()
    ft["expected_recall"], ft["flag"] = ft.expected_recall_nist_train, ft.flag_nist_train
    sel = []
    if cmp is not None:
        c = cmp[cmp.n_test_mol >= max(args.min_mol, 5)]
        flagged = set(map(tuple, ft.loc[ft.flag == "harder", ["fragment", "label"]].values))
        c = c.reindex(c.delta.abs().sort_values(ascending=False).index)
        top = list(map(tuple, c[["fragment", "label"]].values))
        sel = [k for k in top if k in flagged]
        sel += [k for k in top if k not in sel][: max(0, args.n_compare - len(sel))]
        sel = sel[: args.n_compare]
    samples = {n: res["sp3"][n]["samples"] for n in names}
    fp.figure_main(ft, "n_nist_train_mol", "NIST training molecules containing the fragment (+1)",
                   res["sp3"][ref]["trend_nist_train"], samples, cmp, pair or names, sel, os.path.join(args.out, "fig_fragments_main.pdf"),
                   min_mol=args.min_mol, n_label=args.n_label, draw=not args.no_draw)
    fp.figure_class_prf({n: res["sp3"][n]["lt"] for n in names},
                        os.path.join(args.out, "fig_fragments_classes.pdf"))
    fp.figure_oracle_curve(samples, os.path.join(args.out, "fig_fragments_oracle.pdf"))
    fp.figure_incorrect_recall(samples, os.path.join(args.out, "fig_fragments_incorrect.pdf"))
    if len(res["sp3"][ref]["swaps"]):
        fp.figure_swaps(res["sp3"][ref]["swaps"], os.path.join(args.out, "fig_fragments_swaps.pdf"))
    if args.pretrain_split:
        ftp = res["sp3"][ref]["ft"].copy()
        ftp["expected_recall"], ftp["flag"] = ftp.expected_recall_pretrain, ftp.flag_pretrain
        fig, ax = fp.plt.subplots(figsize=(fp.SINGLE * 1.3, 2.4))
        fp.panel_frequency(ax, ftp, "n_pretrain_mol", "IBM-MD training molecules containing the fragment (+1)",
                           res["sp3"][ref]["trend_pretrain"], args.min_mol, n_label=0, draw=False)
        fp._save(fig, os.path.join(args.out, "fig_fragments_pretrain.pdf"))
    if args.brics:
        fp.figure_class_prf({n: res["brics"][n]["lt"] for n in names},
                            os.path.join(args.out, "fig_brics_classes.pdf"), display={})

    # LaTeX rows: flagged or hardest well-supported fragments of the reference model
    t = ft[(ft.n_test_mol >= 5)].sort_values("recall_top1").head(12)
    with open(os.path.join(args.out, "tab_fragments.tex"), "w") as fh:
        for _, r in t.iterrows():
            fh.write(f"\\texttt{{{r.fragment.replace('#', chr(92) + '#')}}} & "
                     f"{fr.SP3_LABEL_DISPLAY.get(r.label, r.label)} & {int(r.n_test_mol)} & "
                     f"{int(r.n_nist_train_mol)} & {100 * r.recall_top1:.0f} "
                     f"[{100 * r.recall_top1_lo:.0f}, {100 * r.recall_top1_hi:.0f}] & "
                     f"{100 * r.expected_recall:.0f} \\\\\n")

    # console digest
    for n in names:
        o = summary["sp3"][n]
        sm = o["seed_mean"]
        print(f"\n== {n} ({o['n_seeds']} seed(s), {N} spectra) ==")
        print("  micro recall/precision/F1 (top-1): " +
              " / ".join(f"{100 * o[k][0]:.1f} [{100 * o[k][1]:.1f}, {100 * o[k][2]:.1f}]"
                         for k in ("micro_recall_top1", "micro_precision_top1", "micro_f1_top1")))
        print(f"  oracle@{args.k} recall (upper bound): {100 * o[f'micro_recall_oracle{args.k}'][0]:.1f}")
        print(f"  incorrect top-1: mean fragment recall {100 * sm['mean_recall_top1_incorrect']:.1f}%, "
              f"all fragments recovered {100 * sm['frac_incorrect_all_fragments_recovered']:.1f}%")
        print("  categories: " + ", ".join(f"{c} {100 * sm['cat_' + c]:.1f}%" for c in fr.ERROR_CATEGORIES))
        if args.brics:
            ob = summary["brics"][n]
            print(f"  BRICS micro F1 (top-1): {100 * ob['micro_f1_top1'][0]:.1f}")
    if pair:
        d = summary["sp3"][f"delta_{pair[0]}_to_{pair[1]}"]
        print(f"\n{pair[1]} − {pair[0]} micro fragment recall: {100 * d['delta']:+.1f} "
              f"[{100 * d['delta_ci'][0]:+.1f}, {100 * d['delta_ci'][1]:+.1f}]")
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
