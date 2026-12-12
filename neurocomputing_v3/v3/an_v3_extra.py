"""Further statistics of the v3 rerun for the core models (discovery set, both formats, aggregated scoring).

1. 95% paired bootstrap intervals (2,000 resamples, seed 42) for baseline accuracy and delta of every cell.
2. Collapse flags (top predicted label > 90%), underpowered counts (b + c < 20), Cochran's Q per model-task.
3. Cross-model agreement: Spearman rho between the nine-perturbation delta vectors of model pairs.
4. Semantic distance: cell-level correlations of d_sem with |delta| and FR, item-level AUROC (with 95% intervals from an
   item-clustered bootstrap with 10,000 resamples for the pooled margin and MiniLM d_sem and the per-task margin and
   MiniLM d_sem; 500 and 1,000 resamples before internal review round 7) of d_sem (three
   encoders), oracle AUROC of the per-perturbation and per-model-perturbation flip rate, token edit distance.
5. Margin quartiles (within model x task), median margins, flips at margins above 4, Jensen-Shannon divergence.
6. Prompt ensembling over the ten conditions; model-matched baseline (cross-fitted best condition, 200 splits).
7. Label mass: share of item-condition pairs with more than half of the probability on the bare letters and on all
   label forms; base-model medians.
Inputs from the earlier study that do not depend on the model run: dsem_encoders.csv, token_edit_distance.csv.
"""
import json, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr, chi2
from sklearn.metrics import roc_auc_score
from an_v3_core import load, exact, holm, PERT, CORE_IT, CORE_BASE, OUTD, HOME

TASKS = ["mnli", "bbh_date", "arc"]
OLD = os.path.join(HOME, "old_outputs")
KEYMAP = {"llama31-8b-it": "llama3.1-8b-instruct", "gemma2-9b-it": "gemma2-9b-it", "qwen25-7b-it": "qwen2.5-7b-instruct"}
rng = np.random.default_rng(42)


def probs(lp):
    v = np.array(list(lp.values())); p = np.exp(v - v.max()); return p / p.sum()


def jsd(p, q):
    m = 0.5 * (p + q)
    kl = lambda a, b: float(np.sum(np.where(a > 0, a * np.log(a / b), 0)))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def auc_ci(y, s, clusters, B=10000, seed=7):
    """AUROC with a 95% percentile interval from a bootstrap over item clusters (all perturbation rows of an item
    stay together, because the rows of one item share its baseline)."""
    y, s, clusters = np.asarray(y), np.asarray(s, float), np.asarray(clusters)
    ok = ~np.isnan(s); y, s, clusters = y[ok], s[ok], clusters[ok]
    a = roc_auc_score(y, s)
    u, inv = np.unique(clusters, return_inverse=True)
    rows = [np.flatnonzero(inv == k) for k in range(len(u))]
    r = np.random.default_rng(seed); vals = []
    for _ in range(B):
        idx = np.concatenate([rows[k] for k in r.integers(0, len(u), len(u))])
        if y[idx].min() != y[idx].max():
            vals.append(roc_auc_score(y[idx], s[idx]))
    return float(a), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def cochran_q(M):
    """M: items x conditions binary correctness."""
    k = M.shape[1]; G = M.sum(0); L = M.sum(1); N = M.sum()
    num = (k - 1) * (k * (G ** 2).sum() - N ** 2); den = k * N - (L ** 2).sum()
    q = num / den if den > 0 else 0.0
    return float(q), float(chi2.sf(q, k - 1))


def main():
    S = {}
    cells, qrows, items, ens, mm, mass = [], [], [], [], [], []
    for fmt in ("bf16", "nf4"):
        for m in CORE_IT + CORE_BASE:
            for t in TASKS:
                d = load(m, fmt, t, "disc")
                if d is None:
                    continue
                d = d[d.cond.isin(["baseline"] + PERT)]
                P = d.pivot(index="idx", columns="cond", values="pred")
                LP = d.pivot(index="idx", columns="cond", values="lp_any")
                gold = d.drop_duplicates("idx").set_index("idx").gold.reindex(P.index)
                ok = P.eq(gold, axis=0).astype(int)
                n = len(P)
                B = rng.integers(0, n, size=(2000, n))
                base = ok.baseline.values
                for c in PERT:
                    pc = ok[c].values
                    b = int(((base == 1) & (pc == 0)).sum()); h = int(((base == 0) & (pc == 1)).sum())
                    dl = 100 * (pc[B].mean(1) - base[B].mean(1))
                    top = P[c].value_counts(normalize=True).iloc[0]
                    jsdv = np.mean([jsd(probs(x), probs(y)) for x, y in zip(LP.baseline, LP[c])])
                    cells.append(dict(model=m, fmt=fmt, task=t, cond=c, instruct=m in CORE_IT, n=n,
                                      acc_base=100 * base.mean(), acc_base_lo=np.percentile(100 * base[B].mean(1), 2.5),
                                      acc_base_hi=np.percentile(100 * base[B].mean(1), 97.5), delta=100 * (h - b) / n,
                                      delta_lo=np.percentile(dl, 2.5), delta_hi=np.percentile(dl, 97.5), b=b, c=h,
                                      ndisc=b + h, underpowered=b + h < 20, p=exact(b, h),
                                      flip=(P[c] != P.baseline).mean(), top_share=100 * top, collapsed=top > .9,
                                      top_share_base=100 * P.baseline.value_counts(normalize=True).iloc[0], jsd=jsdv))
                q, pq = cochran_q(ok[["baseline"] + PERT].values)
                qrows.append(dict(model=m, fmt=fmt, task=t, Q=q, p=pq))
                # item-level rows for margin analyses (instruction models)
                if m in CORE_IT:
                    bl = d[d.cond == "baseline"].set_index("idx").reindex(P.index)
                    for c in PERT:
                        for i, (fl, mg) in enumerate(zip((P[c] != P.baseline).astype(int).values, bl.margin.values)):
                            items.append((fmt, m, t, c, P.index[i], fl, mg))
                # ensembling: mean log probabilities over the ten conditions
                labs = list(LP.baseline.iloc[0].keys())
                avg = [max(labs, key=lambda L: np.mean([LP.loc[i, c][L] for c in ["baseline"] + PERT if L in LP.loc[i, c]]))
                       for i in P.index]
                ens.append(dict(model=m, fmt=fmt, task=t, acc_base=100 * base.mean(),
                                acc_mean_single=100 * ok.mean().mean(), acc_ensemble=100 * np.mean(np.array(avg) == gold.values)))
                # model-matched baseline (cross-fitted best of the ten conditions)
                conds = ["baseline"] + PERT
                harms = []
                for _ in range(200):
                    pr = rng.permutation(n); A, Bh = pr[: n // 2], pr[n // 2:]
                    k = max(conds, key=lambda c: ok[c].values[A].mean())
                    harms.append(max(100 * (ok[k].values[Bh].mean() - ok[c].values[Bh].mean()) for c in conds if c != k))
                mm.append(dict(model=m, fmt=fmt, task=t, mean_largest_harm=float(np.mean(harms))))
                # label mass
                x = d[d.cond.isin(["baseline"] + PERT)]
                mass.append(dict(model=m, fmt=fmt, task=t, share_bare_gt_half=100 * (x.mass_bare > .5).mean(),
                                 share_any_gt_half=100 * (x.mass_any > .5).mean(), median_bare=x.mass_bare.median(),
                                 median_any=x.mass_any.median()))
    C = pd.DataFrame(cells)
    if C.empty:
        print("no data"); return
    for fmt in ("bf16", "nf4"):
        msk = (C.fmt == fmt) & C.instruct
        C.loc[msk, "p_holm"] = holm(C.loc[msk, "p"])
    C.to_csv(os.path.join(OUTD, "cells_core_ci.csv"), index=False)
    Q = pd.DataFrame(qrows)
    for (fmt, inst), g in Q.assign(inst=Q.model.isin(CORE_IT)).groupby(["fmt", "inst"]):
        Q.loc[g.index, "p_holm"] = holm(g.p)
    S["cochran"] = Q.round(4).to_dict("records")
    I = C[C.instruct]
    S["underpowered"] = {fmt: {t: int(g.underpowered.sum()) for t, g in I[I.fmt == fmt].groupby("task")} for fmt in ("bf16", "nf4")}
    S["collapsed_instruct"] = I[I.collapsed][["model", "fmt", "task", "cond", "top_share", "delta"]].round(2).to_dict("records")
    # cross-model agreement
    ag = []
    for fmt in ("bf16", "nf4"):
        for t in TASKS:
            V = {m: I[(I.fmt == fmt) & (I.task == t) & (I.model == m)].set_index("cond").delta.reindex(PERT).values
                 for m in CORE_IT if len(I[(I.fmt == fmt) & (I.task == t) & (I.model == m)])}
            ms = list(V)
            for a in range(len(ms)):
                for b in range(a + 1, len(ms)):
                    r, p = spearmanr(np.round(V[ms[a]], 9), np.round(V[ms[b]], 9))   # equal differences are ties
                    ag.append(dict(fmt=fmt, task=t, pair=f"{ms[a]}|{ms[b]}", rho=r, p=p))
    S["agreement"] = pd.DataFrame(ag).round(3).to_dict("records")
    # semantic distance and token distance
    if os.path.exists(os.path.join(OLD, "dsem_encoders.csv")):
        D = pd.read_csv(os.path.join(OLD, "dsem_encoders.csv"))
        Dm = D[D.encoder == "minilm"].rename(columns={"pert": "cond"})[["task", "cond", "d_sem"]]
        J = I.merge(Dm, on=["task", "cond"], how="left")
        sem = {}
        for fmt in ("bf16", "nf4"):
            g = J[J.fmt == fmt]
            sem[fmt] = dict(r_abs=pearsonr(g.d_sem, g.delta.abs())[0], r_fr=pearsonr(g.d_sem, g.flip)[0],
                            within_fr={t: pearsonr(x.d_sem, x.flip)[0] for t, x in g.groupby("task")},
                            fr_zero=g[g.d_sem.abs() < 1e-9].flip.mean(), fr_pos=g[g.d_sem.abs() >= 1e-9].flip.mean())
        IT = pd.DataFrame(items, columns=["fmt", "model", "task", "cond", "idx", "flip", "margin"])
        for enc in D.encoder.unique():
            De = D[D.encoder == enc].rename(columns={"pert": "cond", "d_sem": f"d_{enc}"})[["task", "cond", f"d_{enc}"]]
            IT = IT.merge(De, on=["task", "cond"], how="left")
        TD = os.path.join(OLD, "token_edit_distance.csv")
        if os.path.exists(TD):
            T = pd.read_csv(TD).rename(columns={"pert": "cond"})
            T["model"] = T.model.map({v: k for k, v in KEYMAP.items()})
            IT = IT.merge(T, on=["model", "task", "cond", "idx"], how="left")
        auc = {}
        for fmt in ("bf16", "nf4"):
            g = IT[IT.fmt == fmt]
            cl = g.task + "|" + g.idx.astype(str)     # clusters = benchmark items, shared by the three models
            r = dict(pooled_margin=roc_auc_score(g.flip, -g.margin))
            r["pooled_margin_ci"] = auc_ci(g.flip, -g.margin, cl)[1:]
            for enc in D.encoder.unique():
                r[f"pooled_{enc}"] = roc_auc_score(g.flip, g[f"d_{enc}"])
            r["pooled_minilm_ci"] = auc_ci(g.flip, g.d_minilm, cl)[1:]
            for t, x in g.groupby("task"):
                r[f"{t}_margin"] = roc_auc_score(x.flip, -x.margin); r[f"{t}_minilm"] = roc_auc_score(x.flip, x.d_minilm)
                clt = x.idx.astype(str)
                r[f"{t}_margin_ci"] = auc_ci(x.flip, -x.margin, clt)[1:]
                r[f"{t}_minilm_ci"] = auc_ci(x.flip, x.d_minilm, clt)[1:]
                for enc in D.encoder.unique():                  # every encoder within the task
                    r[f"{t}_enc_{enc}"] = roc_auc_score(x.flip, x[f"d_{enc}"])
                r[f"{t}_oracle_pert"] = roc_auc_score(x.flip, x.groupby("cond").flip.transform("mean"))
                r[f"{t}_oracle_model_pert"] = roc_auc_score(x.flip, x.groupby(["model", "cond"]).flip.transform("mean"))
                if "tok_dist" in x and x.tok_dist.notna().all():
                    r[f"{t}_tokdist"] = roc_auc_score(x.flip, x.tok_dist)
            # margin quartiles within model x task, defined on the items (each item has nine perturbation rows)
            u = g.drop_duplicates(["model", "task", "idx"])[["model", "task", "idx", "margin"]].copy()
            u["q"] = u.groupby(["model", "task"]).margin.transform(lambda v: pd.qcut(v.rank(method="first"), 4, labels=False))
            g = g.merge(u[["model", "task", "idx", "q"]], on=["model", "task", "idx"], how="left", validate="many_to_one")
            fq = g.groupby("q").flip.mean()
            r["flip_by_quartile"] = fq.round(6).tolist()
            r["share_flips_q0"] = float(g[g.q == 0].flip.sum() / g.flip.sum())
            r["flip_q0_by_task"] = g[g.q == 0].groupby("task").flip.mean().round(4).to_dict()
            r["flip_by_quartile_task"] = {t: x.groupby("q").flip.mean().round(4).tolist() for t, x in g.groupby("task")}
            bm = IT[(IT.fmt == fmt)].drop_duplicates(["model", "task", "idx"])
            r["median_margin_by_task"] = bm.groupby("task").margin.median().round(3).to_dict()
            r["flip_margin_gt4_by_task"] = g[g.margin > 4].groupby("task").flip.mean().round(4).to_dict()
            auc[fmt] = r
        S["semantic"] = sem; S["auroc"] = auc
        # does the margin of the current (bfloat16) prediction tell which baseline answers change when the weights
        # switch to NF4? AUROC of the negated bf16 baseline margin for "NF4 baseline prediction differs", per task,
        # pooled over the three core instruction models and both item sets, with item-clustered intervals
        ff = {}
        for t in ("mnli", "bbh_date", "arc"):
            rows_t = []
            for m in CORE_IT:
                for sset in ("disc", "rep"):
                    a, b = load(m, "bf16", t, sset), load(m, "nf4", t, sset)
                    if a is None or b is None:
                        continue
                    a = a[a.cond == "baseline"].set_index("idx"); b = b[b.cond == "baseline"].set_index("idx")
                    j = a[["pred", "margin"]].join(b[["pred"]], rsuffix="_nf4", how="inner")
                    rows_t += [(m, sset, i, float(r.pred != r.pred_nf4), -float(r.margin)) for i, r in j.iterrows()]
            if rows_t:
                F = pd.DataFrame(rows_t, columns=["model", "set", "idx", "y", "s"])
                if F.y.nunique() == 2:
                    a_, lo, hi = auc_ci(F.y, F.s, F.set + "|" + F.idx.astype(str))
                    ff[t] = dict(n=len(F), flips=int(F.y.sum()), auc=a_, ci=[lo, hi],
                                 by_model={m: roc_auc_score(x.y, x.s) for m, x in F.groupby("model") if x.y.nunique() == 2},
                                 by_model_changed={m: [int(x.y.sum()), len(x)] for m, x in F.groupby("model")})
        S["format_flip_auc"] = ff
        S["jsd_corr"] = {fmt: dict(r_fr=pearsonr(g.jsd, g.flip)[0], r_dsem=pearsonr(g.jsd, g.d_sem)[0])
                         for fmt, g in J.groupby("fmt")}
    S["ensemble"] = pd.DataFrame(ens).round(2).to_dict("records")
    S["model_matched"] = pd.DataFrame(mm).round(2).to_dict("records")
    S["label_mass"] = pd.DataFrame(mass).round(3).to_dict("records")
    json.dump(S, open(os.path.join(OUTD, "extra_summary.json"), "w"), indent=1, default=float)
    print(json.dumps({k: S[k] for k in ("underpowered", "collapsed_instruct", "semantic", "auroc", "jsd_corr") if k in S},
                     indent=1, default=float)[:6000])
    print(pd.DataFrame(S["ensemble"]).to_string(index=False))
    print(pd.DataFrame(S["model_matched"]).to_string(index=False))
    print(pd.DataFrame(S["label_mass"]).to_string(index=False))


if __name__ == "__main__":
    main()
