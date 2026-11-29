"""Recompute the paper's tables from per-sample predictions and compare them with the published values.

Every cell is evaluated with matformer.evaluation.metrics (distinct valid candidates, InChIKey without stereo,
Top-K over the first K distinct candidates), averaged over the seeds of its job, and printed next to the value
in the paper. Sources:

  --ledger paper/ledger.csv --outputs <dir>      the paper's own predictions (archive / our cluster outputs)
  --state <runner state.json> --outputs <dir>    predictions of a reproduction run by `python -m matformer.paper run`

    python -m matformer.paper tables [--table table1_comparison ...] [--nist-only] [--workers 8]
"""
from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .registry import TABLES

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
KS = (1, 5, 10)


def score_file(path: str, cache_dir: str | None = None, beam: int = 10) -> dict:
    """Top-K accuracy (%) and n of one predictions parquet over its first `beam` hypotheses (cached by file content
    hash and beam)."""
    h = hashlib.sha1(open(path, "rb").read()).hexdigest()[:16] + f"_b{beam}"
    cached = os.path.join(cache_dir, f"{h}.json") if cache_dir else None
    if cached and os.path.exists(cached):
        return json.load(open(cached))
    from matformer.evaluation.metrics import per_sample_table
    pred = pd.read_parquet(path)
    if "index" in pred:
        pred = pred.sort_values("index")
    t = per_sample_table(pred["target"].tolist(), [list(p)[:beam] for p in pred["preds"]])
    out = {f"top{k}": float(t[f"top{k}"].mean() * 100) for k in KS}
    out["n"] = int(len(t))
    if cached:
        os.makedirs(cache_dir, exist_ok=True)
        json.dump(out, open(cached, "w"))
    return out


def sources_from_ledger(ledger_rows: list[dict], outputs: str) -> dict[str, list[str]]:
    """job prefix (e.g. b10:full_cw01) -> prediction files of its seeds."""
    out: dict[str, list[str]] = {}
    for r in ledger_rows:
        if not r["predictions"]:
            continue
        root = REPO if r["location"] == "local" else outputs
        out.setdefault(r["job"].rsplit(":", 1)[0], []).append(os.path.join(root, r["predictions"]))
    return out


def sources_from_state(state: dict, outputs: str) -> dict[str, list[str]]:
    """The same for a reproduction: predictions of each finished job of the runner state."""
    from .ledger import BASE_FILES
    out: dict[str, list[str]] = {}
    for jid, s in state.items():
        if s.get("status") != "done":
            continue
        prefix, seed = jid.rsplit(":", 1)
        kind = prefix.split(":")[0]
        if kind.startswith("baseline"):
            ibm, nist = BASE_FILES[prefix.split(":")[1]][int(seed[1:])]
            out.setdefault(f"baseline:{prefix.split(':')[1]}", []).append(os.path.join(outputs, nist))
            if ibm:
                out.setdefault(f"baseline_ibm:{prefix.split(':')[1]}", []).append(os.path.join(outputs, ibm))
            continue
        if kind == "pre" or not s.get("run_id"):
            continue
        sub = "predictions_b10" if kind.startswith("b10") else "predictions"
        out.setdefault(prefix, []).append(os.path.join(outputs, sub, s["run_id"], "test_predictions.parquet"))
    return out


def build(sources: dict[str, list[str]], tables=None, nist_only=False, workers=4, cache_dir=None) -> dict:
    """{table: [{label, cells: {col: (mean, sd, n_seeds)}, paper: {...}}]}"""
    wanted = {}
    for t in tables or TABLES:
        for row in TABLES[t]:
            for side, src in (("ibm", row.ibm), ("nist", row.nist)):
                if src and not (nist_only and side == "ibm") and src in sources:
                    for f in sources[src]:
                        wanted[(f, row.beam)] = None
    keys = [k for k in wanted if os.path.exists(k[0])]
    with ProcessPoolExecutor(workers) as ex:
        scores = dict(zip(keys, ex.map(score_file, [k[0] for k in keys], [cache_dir] * len(keys), [k[1] for k in keys])))
    result = {}
    for t in tables or TABLES:
        rows = []
        for row in TABLES[t]:
            cells = {}
            for side, src in (("ibm", row.ibm), ("nist", row.nist)):
                if not src or (nist_only and side == "ibm"):
                    continue
                got = [scores[(f, row.beam)] for f in sources.get(src, []) if (f, row.beam) in scores]
                for k in KS:
                    vals = [g[f"top{k}"] for g in got]
                    if vals:
                        cells[f"{side}_top{k}"] = (float(np.mean(vals)),
                                                   float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, len(vals))
            rows.append(dict(label=row.label, cells=cells, paper=row.paper, note=row.note))
        result[t] = rows
    return result


def report(result: dict) -> tuple[str, int]:
    """Markdown tables (reproduced vs paper). A recomputed cell that equals the published value to one decimal is
    shown plain; one that differs by 0.1 is marked `~` (the published value came from an earlier rounding of the
    same predictions); larger differences are marked `!` and counted."""
    lines, bad, near = [], 0, 0
    for t, rows in result.items():
        cols = sorted({c for r in rows for c in (*r["cells"], *r["paper"])},
                      key=lambda c: (c.split("_")[0] != "ibm", int(c.split("top")[1])))
        lines += [f"\n### {t}\n", "| row | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for r in rows:
            out = []
            for c in cols:
                got, pub = r["cells"].get(c), r["paper"].get(c)
                if got is None:
                    out.append(f"— (paper {pub})" if pub is not None else "")
                    continue
                txt = f"{got[0]:.1f}" + (f"±{got[1]:.1f}" if got[2] > 1 and c.endswith("top1") else "")
                if pub is not None:
                    d = abs(round(got[0], 1) - pub)
                    if d > 0.15:
                        bad += 1
                        txt += f" ! (paper {pub})"
                    elif d > 0.05:
                        near += 1
                        txt += f" ~ (paper {pub})"
                out.append(txt)
            lines.append(f"| {r['label']} | " + " | ".join(out) + " |")
    lines.append(f"\n{near} cells differ from the published value by 0.1 (~), {bad} by more (!)")
    return "\n".join(lines), bad
