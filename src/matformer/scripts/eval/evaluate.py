"""Compute reported metrics from saved per-sample predictions (``matformer.evaluation``).

Predictions files are written by the test callback to
``<results>/predictions/<run_id>/test_predictions.parquet`` with columns
``index, target, preds (list[str]), scores (list[float])``.

  # one run (or several seeds of one configuration → mean ± sd as well)
  python -m matformer.scripts.eval.evaluate run1.parquet [run2.parquet ...] --out m.json
  # paired comparison of two models on the same test molecules (B minus A)
  python -m matformer.scripts.eval.evaluate --compare A.parquet B.parquet --out c.json
  # also write the per-sample table (hits, ranks, similarity) next to --out
  python -m matformer.scripts.eval.evaluate run.parquet --out m.json --per-sample
"""
import argparse
import json
import os

import pandas as pd

from matformer.evaluation.metrics import aggregate, compare, per_sample_table, summarize_seeds


def load_table(path: str, top: int) -> pd.DataFrame:
    pred = pd.read_parquet(path)
    beams = [list(p)[:top] for p in pred["preds"]]
    return per_sample_table(pred["target"].tolist(), beams)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("predictions", nargs="*")
    p.add_argument("--compare", nargs=2, metavar=("A", "B"))
    p.add_argument("--beams", type=int, default=50, help="use at most this many beams per sample")
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--per-sample", action="store_true")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    if args.compare:
        a, b = (load_table(x, args.beams) for x in args.compare)
        result = {"a": args.compare[0], "b": args.compare[1], **compare(a, b, n_boot=args.n_boot)}
    else:
        if not args.predictions:
            p.error("give predictions files or --compare A B")
        runs = {}
        for path in args.predictions:
            table = load_table(path, args.beams)
            runs[path] = aggregate(table, n_boot=args.n_boot)
            if args.per_sample:
                table.to_parquet(os.path.splitext(args.out)[0] + "_" +
                                 os.path.basename(os.path.dirname(path) or path) + "_samples.parquet")
        result = {"runs": runs, "beams": args.beams}
        if len(runs) > 1:
            result["across_runs"] = summarize_seeds(runs.values())

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2, default=float)
    print(json.dumps(result if args.compare else result.get("across_runs", result), indent=2, default=float)[:4000])


if __name__ == "__main__":
    main()
