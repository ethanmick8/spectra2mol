"""Re-ranking and test-time augmentation (TTA) prototype on beam candidates (rerank_candidates.py output).

Candidates = unique valid molecules in beam order (the evaluation protocol's top-k list). Criteria per
candidate (features of its best-scoring beam):
  bscore length-normalised beam log-prob          dup    log #beams that decode to the molecule
  coca   CoCa spectrum-SMILES cosine similarity   tta_*  per-token log-prob under each spectral view
Rankers (fitted on NIST val with a listwise softmax loss over each molecule's candidates, tested on test):
  beam order (baseline) | beam + w*coca | TTA mean | TTA LOSN (learned weights on the sorted view scores)
  linear (all criteria) | Choquet (monotone 2-additive: positive linear + min + max pair terms)
Criteria are mapped to [0, 1] by their empirical CDF over val candidates, so the Choquet min/max terms
compare commensurate quantities.

python -m matformer.scripts.eval.rerank_analysis --cands results/rerank_tta/cands_4gl8zrxh.parquet \
    --out results/rerank_tta
"""
import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

VIEWS = ["orig", "sh-6", "sh-3", "sh+3", "sh+6", "sm1.5", "sm3"]


def candidates(d):
    """One row per (split, mol, unique valid molecule) with criteria; hit = target."""
    d = d[d.key.notna()].copy()
    for v in VIEWS:
        d[f"tta_{v}"] = d[f"lp_{v}"] / d["ntok"]
    d = d.sort_values(["split", "mol", "beam"])
    first = d.groupby(["split", "mol", "key"], sort=False).head(1).copy()
    dup = d.groupby(["split", "mol", "key"]).size().rename("dup_n")
    first = first.join(dup, on=["split", "mol", "key"])
    first["dup"] = np.log(first["dup_n"])
    first["hit"] = (first.key == first.target_key).astype(float)
    first["rank0"] = first.groupby(["split", "mol"]).cumcount()
    first["bscore"] = first["beam_score"]
    return first.reset_index(drop=True)


def n_mols(d, split):
    return d[d.split == split].mol.nunique()


class ECDF:
    def __init__(self, x):
        self.s = np.sort(np.asarray(x, float))

    def __call__(self, x):
        return np.searchsorted(self.s, np.asarray(x, float), side="right") / len(self.s)


def groups(c):
    """List of (index array) per molecule, candidates in beam order."""
    return [g.index.values for _, g in c.groupby(["split", "mol"], sort=False)]


def listwise_fit(X, hit, grp, score_fn, params, l2=1e-3, steps=400, lr=0.05):
    """Maximise log softmax-probability of the hit candidate per molecule (molecules with a hit only)."""
    Xt, ht = torch.tensor(X, dtype=torch.float32), torch.tensor(hit, dtype=torch.float32)
    gs = [torch.tensor(g) for g in grp if hit[g].sum() > 0]
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        s = score_fn(Xt)
        loss = torch.stack([-(torch.log_softmax(s[g], 0) * ht[g]).sum() for g in gs]).mean()
        loss = loss + l2 * sum((p ** 2).sum() for p in params)
        loss.backward()
        opt.step()
    return loss.item()


class Linear:
    def __init__(self, k):
        self.w = torch.zeros(k, requires_grad=True)
        self.w.data[0] = 1.0  # start at the beam order (first feature = beam)

    def __call__(self, X):
        return X @ self.w

    params = property(lambda self: [self.w])


class Choquet2:
    """Monotone 2-additive Choquet integral: sum_i a_i x_i + sum_{i<j} b_ij min(x_i,x_j) + c_ij max(x_i,x_j),
    a, b, c >= 0 (softplus). Every 2-additive capacity has this form; b = complementarity, c = redundancy."""

    def __init__(self, k, temp=10.0):
        self.k, self.pairs, self.temp = k, list(itertools.combinations(range(k), 2)), temp
        self.a = torch.full((k,), -4.0, requires_grad=True)
        self.a.data[0] = 0.5
        self.b = torch.full((len(self.pairs),), -4.0, requires_grad=True)
        self.c = torch.full((len(self.pairs),), -4.0, requires_grad=True)

    def __call__(self, X):
        a, b, c = F.softplus(self.a), F.softplus(self.b), F.softplus(self.c)
        i, j = zip(*self.pairs)
        xi, xj = X[:, list(i)], X[:, list(j)]
        s = X @ a + torch.minimum(xi, xj) @ b + torch.maximum(xi, xj) @ c
        return self.temp * s

    params = property(lambda self: [self.a, self.b, self.c])

    def summary(self, names):
        a, b, c = (F.softplus(t).detach().numpy() for t in (self.a, self.b, self.c))
        tot = a.sum() + b.sum() + c.sum()
        sh = a.copy()
        for (i, j), bi, ci in zip(self.pairs, b, c):
            sh[i] += (bi + ci) / 2
            sh[j] += (bi + ci) / 2
        inter = {f"{names[i]}x{names[j]}": float((bi - ci) / tot) for (i, j), bi, ci in zip(self.pairs, b, c)}
        return {"shapley": dict(zip(names, (sh / tot).round(4).tolist())), "interaction": inter}


class LOSN:
    """Ordered weighted average of the per-view scores (sorted descending), weights = softmax(theta)."""

    def __init__(self, k):
        self.t = torch.zeros(k, requires_grad=True)

    def __call__(self, X):
        return 10.0 * (torch.sort(X, dim=1, descending=True).values @ torch.softmax(self.t, 0))

    params = property(lambda self: [self.t])


def topk_hits(c, score, ks=(1, 5, 10)):
    """Per-molecule hit flags at each k after sorting candidates by score (ties keep beam order)."""
    c = c.assign(_s=score)
    out = {}
    for (sp, mol), g in c.groupby(["split", "mol"], sort=False):
        g = g.sort_values(["_s", "rank0"], ascending=[False, True])
        h = g.hit.values
        out[(sp, mol)] = [float(h[:k].sum() > 0) for k in ks]
    return out


def boot_delta(a, b, n=4000, seed=0):
    a, b = np.asarray(a), np.asarray(b)
    r = np.random.default_rng(seed)
    idx = r.integers(0, len(a), (n, len(a)))
    d = (a[idx] - b[idx]).mean(1)
    return 100 * (a - b).mean(), 100 * np.percentile(d, 2.5), 100 * np.percentile(d, 97.5)


def fig_deltas(all_hits, names, path):
    """Change in test Top-1 / Top-5 vs beam order per ranker: one marker per seed, bar = seed mean (95% CI)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tags = list(all_hits)
    keys = list(all_hits[tags[0]]["beam order"])
    names = [n for n in names if n != "beam order"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 0.42 * len(names) + 1.0), sharey=True)
    for j, (ax, k) in enumerate(zip(axs, (1, 5))):
        for i, n in enumerate(names):
            a = np.mean([[all_hits[t][n][q][j] for q in keys] for t in tags], 0)
            b = np.mean([[all_hits[t]["beam order"][q][j] for q in keys] for t in tags], 0)
            m, lo, hi = boot_delta(a, b)
            ax.barh(i, m, height=0.6, color="#4C72B0" if "Choquet" not in n else "#C44E52",
                    xerr=[[m - lo], [hi - m]], error_kw=dict(lw=0.8))
            for t in tags:
                d = 100 * (np.mean([all_hits[t][n][q][j] for q in keys]) - np.mean([all_hits[t]["beam order"][q][j] for q in keys]))
                ax.plot(d, i, "o", ms=3, color="0.15", zorder=3)
        ax.axvline(0, color="0.3", lw=0.6)
        ax.set_xlabel(f"\u0394 Top-{k} vs beam order (pp)")
        ax.grid(axis="x", color="0.92", lw=0.5)
        ax.set_axisbelow(True)
    axs[0].set_yticks(range(len(names)), names)
    axs[0].invert_yaxis()
    fig.suptitle(f"NIST test re-ranking / TTA (seed mean, 95% CI; dots = {len(tags)} seeds)", fontsize=9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=200)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cv", type=int, default=5)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    report, tables, all_hits = {}, [], {}
    for path in args.cands:
        tag = os.path.basename(path).replace("cands_", "").replace(".parquet", "")
        raw = pd.read_parquet(path)
        c = candidates(raw)
        has_coca = "coca" in c and c.coca.notna().all()
        crit = ["bscore", "dup"] + (["coca"] if has_coca else []) + ["tta_mean"]
        c["tta_mean"] = c[[f"tta_{v}" for v in VIEWS]].mean(1)
        val, test = c[c.split == "val"], c[c.split == "test"]
        ec = {k: ECDF(val[k]) for k in crit + [f"tta_{v}" for v in VIEWS]}
        U = {k: ec[k](c[k]) for k in ec}

        def mat(cols, idx):
            return np.stack([U[k][idx] for k in cols], 1)

        vi, ti = val.index.values, test.index.values
        oracle = {sp: c[c.split == sp].groupby("mol").hit.max().mean() for sp in ("val", "test")}
        n_cand = c.groupby(["split", "mol"]).size().mean()

        def fit_eval(make, cols, fit_idx, ev_idx):
            model = make(len(cols))
            Xf = mat(cols, fit_idx)
            gf = [np.searchsorted(fit_idx, g) for g in groups(c.loc[fit_idx])]
            listwise_fit(Xf, c.hit.values[fit_idx], gf, model, model.params)
            with torch.no_grad():
                s = model(torch.tensor(mat(cols, ev_idx), dtype=torch.float32)).numpy()
            return model, s

        rankers = {
            "beam order": lambda idx, fit_idx=None: (None, -c.rank0.values[idx].astype(float)),
            "TTA mean": lambda idx, fit_idx=None: (None, c.tta_mean.values[idx]),
            "TTA LOSN": lambda idx, fit_idx: fit_eval(LOSN, [f"tta_{v}" for v in VIEWS], fit_idx, idx),
            "linear (all)": lambda idx, fit_idx: fit_eval(Linear, crit, fit_idx, idx),
            "Choquet (all)": lambda idx, fit_idx: fit_eval(Choquet2, crit, fit_idx, idx),
        }
        rankers["beam + dup"] = lambda idx, fit_idx: fit_eval(Linear, ["bscore", "dup"], fit_idx, idx)
        if has_coca:
            rankers["beam + CoCa"] = lambda idx, fit_idx: fit_eval(Linear, ["bscore", "coca"], fit_idx, idx)

        # (1) cross-validation on val: the go/no-go signal
        mols = val.mol.unique()
        rng = np.random.default_rng(0)
        folds = np.array_split(rng.permutation(mols), args.cv)
        cv = {n: [] for n in rankers}
        for f in folds:
            ev_idx = val.index.values[val.mol.isin(f).values]
            fit_idx = val.index.values[~val.mol.isin(f).values]
            for n, r in rankers.items():
                _, s = r(ev_idx, fit_idx)
                h = topk_hits(c.loc[ev_idx], s)
                cv[n] += [v for v in h.values()]
        cv_tab = {n: (100 * np.array(v).mean(0)).round(2).tolist() for n, v in cv.items()}
        # (2) fit on all of val, evaluate on test
        test_hits, models = {}, {}
        for n, r in rankers.items():
            mdl, s = r(ti, vi)
            models[n] = mdl
            test_hits[n] = topk_hits(test, s)
        all_hits[tag] = test_hits
        base = test_hits["beam order"]
        keys = list(base)
        rows = []
        for n, h in test_hits.items():
            row = {"model": tag, "ranker": n}
            for j, k in enumerate((1, 5, 10)):
                a = [h[q][j] for q in keys]
                b = [base[q][j] for q in keys]
                m, lo, hi = boot_delta(a, b)
                row[f"Top{k}"] = round(100 * np.mean(a), 2)
                row[f"dTop{k}"] = f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]"
            row["cv_val_Top1"] = cv_tab[n][0]
            row["cv_val_Top5"] = cv_tab[n][1]
            rows.append(row)
        tab = pd.DataFrame(rows)
        tables.append(tab)
        ch = models["Choquet (all)"]
        report[tag] = {"n_val": n_mols(c, "val"), "n_test": n_mols(c, "test"), "mean_unique_cands": round(n_cand, 2),
                       "oracle_at_all": {k: round(100 * v, 2) for k, v in oracle.items()},
                       "cv_val": cv_tab, "choquet": ch.summary(crit),
                       "linear_w": dict(zip(crit, models["linear (all)"].w.detach().numpy().round(3).tolist())),
                       "losn_w": dict(zip([f"rank{i + 1}" for i in range(len(VIEWS))],
                                          torch.softmax(models["TTA LOSN"].t, 0).detach().numpy().round(3).tolist()))}
        print(f"== {tag}: val/test mols {report[tag]['n_val']}/{report[tag]['n_test']}, "
              f"unique cands {n_cand:.1f}, oracle val {100 * oracle['val']:.1f} test {100 * oracle['test']:.1f}")
        print(tab.to_string(index=False))
        print(json.dumps({k: report[tag][k] for k in ("choquet", "linear_w", "losn_w")}, indent=1))
    if len(all_hits) > 1:  # seed-averaged per-molecule hits (same test molecules), paired bootstrap
        tags = list(all_hits)
        names = [n for n in all_hits[tags[0]] if all(n in all_hits[t] for t in tags)]
        keys = list(all_hits[tags[0]]["beam order"])
        rows = []
        for n in names:
            row = {"model": "pooled (" + "+".join(tags) + ")", "ranker": n}
            for j, k in enumerate((1, 5, 10)):
                a = np.mean([[all_hits[t][n][q][j] for q in keys] for t in tags], 0)
                b = np.mean([[all_hits[t]["beam order"][q][j] for q in keys] for t in tags], 0)
                m, lo, hi = boot_delta(a, b)
                row[f"Top{k}"] = round(100 * a.mean(), 2)
                row[f"dTop{k}"] = f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]"
            rows.append(row)
        pooled = pd.DataFrame(rows)
        tables.append(pooled)
        print("== pooled over seeds")
        print(pooled.to_string(index=False))
        fig_deltas(all_hits, names, os.path.join(args.out, "fig_rerank_tta"))
    pd.concat(tables).to_csv(os.path.join(args.out, "rerank_table.csv"), index=False)
    json.dump(report, open(os.path.join(args.out, "rerank_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
