"""Full vs 2-additive Choquet re-ranking, with flexible ceilings (rerank_analysis.py candidates and fitting).

Rankers on the same [0, 1] criteria (val ECDF), fitted on NIST val (listwise softmax), tested on test:
  linear | Choquet 2-additive | Choquet full (all 2^n - 1 subsets, monotone capacity) |
  monotone MLP (non-negative weights: any monotone non-additive shape) | MLP (unconstrained)
The monotone MLP is the ceiling for every monotone aggregator, Choquet included; the MLP for any aggregator.

python -m matformer.scripts.eval.rerank_fullchoquet --cands results/rerank_tta/beam50/cands_4gl8zrxh.parquet \
    --out results/rerank_tta/beam50/fullchoquet
"""
import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from matformer.scripts.eval.rerank_analysis import (ECDF, VIEWS, Choquet2, Linear, boot_delta, candidates,
                                                    groups, listwise_fit, topk_hits)


class ChoquetFull:
    """Discrete Choquet integral with a learned monotone capacity on all subsets.

    mu(A) = max_{i in A} mu(A \\ {i}) + softplus(r_A), mu(empty) = 0: monotone by construction.
    C(x) = sum_k (x_(k) - x_(k+1)) mu({indices of the k largest}), x_(n+1) = 0."""

    def __init__(self, n, temp=10.0):
        self.n, self.temp = n, temp
        self.subsets = [s for k in range(1, n + 1) for s in itertools.combinations(range(n), k)]
        self.idx = {s: i for i, s in enumerate(self.subsets)}
        self.r = torch.full((len(self.subsets),), -3.0, requires_grad=True)
        with torch.no_grad():  # start near "first criterion only" (beam score), like the other rankers
            for s, i in self.idx.items():
                if 0 in s and len(s) == 1:
                    self.r[i] = 0.5

    def capacity(self):
        inc = F.softplus(self.r)
        mu = {(): torch.zeros(())}
        for s in self.subsets:
            prev = torch.stack([mu[tuple(x for x in s if x != i)] for i in s]).max()
            mu[s] = prev + inc[self.idx[s]]
        return mu

    def __call__(self, X):
        mu = self.capacity()
        xs, order = torch.sort(X, dim=1, descending=True)
        nxt = torch.cat([xs[:, 1:], torch.zeros(X.shape[0], 1)], 1)
        # mu of the top-k set per row: encode the set as a bitmask and look it up
        table = torch.zeros(2 ** self.n)
        for s, v in mu.items():
            table[sum(1 << i for i in s)] = v
        bits = torch.cumsum(1 << order, dim=1)
        return self.temp * ((xs - nxt) * table[bits]).sum(1)

    params = property(lambda self: [self.r])

    def summary(self, names):
        mu = {s: float(v) for s, v in self.capacity().items()}
        top = mu[tuple(range(self.n))]
        mob = {}
        for s in self.subsets:  # Moebius transform m(A) = sum_{B subset A} (-1)^{|A|-|B|} mu(B)
            mob[s] = sum((-1) ** (len(s) - k) * mu[b] for k in range(len(s) + 1) for b in itertools.combinations(s, k))
        by_order = {k: sum(abs(v) for s, v in mob.items() if len(s) == k) / top for k in range(1, self.n + 1)}
        shap = {names[i]: sum(v / len(s) for s, v in mob.items() if i in s) / top for i in range(self.n)}
        return {"shapley": {k: round(v, 4) for k, v in shap.items()},
                "abs_moebius_mass_by_order": {k: round(v, 4) for k, v in by_order.items()},
                "top_higher_order_terms": {"x".join(names[i] for i in s): round(v / top, 4)
                                           for s, v in sorted(((s, v) for s, v in mob.items() if len(s) >= 3),
                                                              key=lambda kv: -abs(kv[1]))[:4]}}


class MonoMLP:
    """Monotone increasing in every input: non-negative weights (softplus) and increasing activations."""

    def __init__(self, n, h=16, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.W1 = (torch.randn(n, h, generator=g) * 0.3 - 1).requires_grad_()
        self.b1 = torch.zeros(h, requires_grad=True)
        self.W2 = (torch.randn(h, h, generator=g) * 0.3 - 1).requires_grad_()
        self.b2 = torch.zeros(h, requires_grad=True)
        self.w3 = (torch.randn(h, generator=g) * 0.3 - 1).requires_grad_()

    def __call__(self, X):
        z = torch.tanh(X @ F.softplus(self.W1) + self.b1)
        z = torch.tanh(z @ F.softplus(self.W2) + self.b2)
        return 10.0 * (z @ F.softplus(self.w3))

    params = property(lambda self: [self.W1, self.b1, self.W2, self.b2, self.w3])


class MLP:
    def __init__(self, n, h=16, seed=0):
        torch.manual_seed(seed)
        self.net = torch.nn.Sequential(torch.nn.Linear(n, h), torch.nn.Tanh(), torch.nn.Linear(h, h),
                                       torch.nn.Tanh(), torch.nn.Linear(h, 1))

    def __call__(self, X):
        return 10.0 * self.net(X).squeeze(-1)

    params = property(lambda self: list(self.net.parameters()))


RANKERS = {"linear": Linear, "Choquet 2-add": Choquet2, "Choquet full": ChoquetFull,
           "monotone MLP": MonoMLP, "MLP": MLP}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cv", type=int, default=5)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    rows, summ = [], {}
    for path in args.cands:
        tag = os.path.basename(path).replace("cands_", "").replace(".parquet", "")
        c = candidates(pd.read_parquet(path))
        c["tta_mean"] = c[[f"tta_{v}" for v in VIEWS]].mean(1)
        crit = ["bscore", "dup", "coca", "tta_mean"]
        val = c[c.split == "val"]
        U = np.stack([ECDF(val[k])(c[k]) for k in crit], 1)

        def fit_eval(make, fit_idx, ev_idx):
            mdl = make(len(crit))
            gf = [np.searchsorted(fit_idx, g) for g in groups(c.loc[fit_idx])]
            listwise_fit(U[fit_idx], c.hit.values[fit_idx], gf, mdl, mdl.params)
            with torch.no_grad():
                return mdl, mdl(torch.tensor(U[ev_idx], dtype=torch.float32)).numpy()

        # 5-fold CV on val (unbiased), then fit on all of val -> test
        mols = val.mol.unique()
        folds = np.array_split(np.random.default_rng(0).permutation(mols), args.cv)
        cv = {n: [] for n in RANKERS}
        for f in folds:
            ev = val.index.values[val.mol.isin(f).values]
            fi = val.index.values[~val.mol.isin(f).values]
            for n, mk in RANKERS.items():
                cv[n] += list(topk_hits(c.loc[ev], fit_eval(mk, fi, ev)[1]).values())
        test = c[c.split == "test"]
        vi, ti = val.index.values, test.index.values
        base = topk_hits(test, -test.rank0.values.astype(float))
        hits, models = {}, {}
        for n, mk in RANKERS.items():
            models[n], s = fit_eval(mk, vi, ti)
            hits[n] = topk_hits(test, s)
        keys = list(base)
        for n in RANKERS:
            r = {"model": tag, "ranker": n, "cv_val_Top1": round(100 * np.mean([h[0] for h in cv[n]]), 2),
                 "cv_val_Top5": round(100 * np.mean([h[1] for h in cv[n]]), 2)}
            for j, k in enumerate((1, 5, 10)):
                a = [hits[n][q][j] for q in keys]
                m, lo, hi = boot_delta(a, [base[q][j] for q in keys])
                ml, lol, hil = boot_delta(a, [hits["linear"][q][j] for q in keys])
                r[f"Top{k}"] = round(100 * np.mean(a), 2)
                r[f"dTop{k}_vs_beam"] = f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]"
                r[f"dTop{k}_vs_linear"] = f"{ml:+.1f} [{lol:+.1f}, {hil:+.1f}]"
            rows.append(r)
        r = {"model": tag, "ranker": "beam order", "cv_val_Top1": None, "cv_val_Top5": None}
        for j, k in enumerate((1, 5, 10)):
            r[f"Top{k}"] = round(100 * np.mean([base[q][j] for q in keys]), 2)
        rows.insert(len(rows) - len(RANKERS), r)
        summ[tag] = {"choquet_full": models["Choquet full"].summary(crit),
                     "choquet_2add": models["Choquet 2-add"].summary(crit)}
        print(pd.DataFrame([x for x in rows if x["model"] == tag]).to_string(index=False))
        print(json.dumps(summ[tag], indent=1))
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "fullchoquet_table.csv"), index=False)
    json.dump(summ, open(os.path.join(args.out, "fullchoquet_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
