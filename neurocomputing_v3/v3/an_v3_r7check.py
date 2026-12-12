"""Checks after internal review round 7 (CPU only; writes only analysis_v3/checks/r7check_*.json and r7check_boot_precision.csv).
A. Free-form answers of the core instruction models (discovery items, ten conditions) whose label appears within the
   first 40 characters but differs from the constrained prediction: position of the label (start of the answer or after
   other text), first characters, agreement with the bare-letter prediction, and the constrained decision margin (nats)
   compared with all answers. Uses the extraction of an_v3_pos.
B. Cross-fitted relation of baseline accuracy and largest gain over the 15 instruction-tuned models (as in
   an_v3_rel.relation, own random stream): mean rho, spread of its permutation distribution, spread of the
   split-averaged held-out gain ranks, and how often each model selects the same perturbation over the splits.
C. Monte Carlo precision of the item-clustered bootstrap intervals of the margin AUROC: the intervals of the paper
   (500 resamples within a task; 1,000 within single models, for the format changes, and pooled) recomputed with
   10,000 resamples.
D. Post hoc exact McNemar tests of the filler layouts against the instruction-first prompt (MultiNLI, discovery items,
   the comparisons of Section 4.8), Holm over these six tests."""
import json, os
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from an_v3_pos import label_pos, SOL_CHARS, CORE, TASKS, PERT, RES, OUTD, HOME, paired
from an_v3_core import load, holm
from an_v3_rel import REL15, correct_matrix

CHK = os.path.join(OUTD, "checks")


def part_a():
    data = json.load(open(os.path.join(HOME, "items_v3.json")))["tasks"]
    rows, allm = [], []
    for m in CORE:
        for fmt in ("bf16", "nf4"):
            for t in TASKS:
                F = pd.DataFrame([json.loads(l) for l in open(os.path.join(RES, m, fmt, f"{t}_disc_free.jsonl"))])
                C = pd.DataFrame([json.loads(l) for l in open(os.path.join(RES, m, fmt, f"{t}_disc.jsonl"))])
                C = C[C.cond.isin(["baseline"] + PERT)][["idx", "cond", "pred", "gold", "pred_bare", "margin"]]
                J = F.merge(C, on=["idx", "cond", "gold"], how="inner")
                labs = {it["idx"]: it["labels"] for it in data[t] if it["set"] == "disc"}
                J["pos"] = [label_pos(s, labs[i], t)[1] for s, i in zip(J.text, J.idx)]
                allm += J.margin.tolist()
                E = J[(J.fpred != J.pred) & J.fpred.notna() & J.pos.notna() & (J.pos < SOL_CHARS)]
                for _, r in E.iterrows():
                    rows.append(dict(model=m, fmt=fmt, task=t, cond=r.cond, pos=int(r.pos), n_new=int(r.n_new),
                                     eq_bare=bool(r.fpred == r.pred_bare), margin=float(r.margin), start=r.text[:12]))
    E = pd.DataFrame(rows); S0 = E[E.pos <= 3]; allm = np.array(allm)
    out = dict(n_early=len(E), at_start=len(S0), after_text=int((E.pos > 3).sum()),
               eq_bare=int(E.eq_bare.sum()), eq_bare_at_start=int(S0.eq_bare.sum()),
               start_chars_at_start=S0.start.str[:2].value_counts().head(10).to_dict(),
               starts_after_text=E[E.pos > 3].start.value_counts().head(8).to_dict(),
               margin_median_early=float(E.margin.median()), margin_median_all=float(np.median(allm)),
               share_margin_lt05_early=float((E.margin < .5).mean()), share_margin_lt1_early=float((E.margin < 1).mean()),
               share_margin_lt05_all=float((allm < .5).mean()), share_margin_lt1_all=float((allm < 1).mean()),
               by_model_fmt={f"{a}|{b}": int(v) for (a, b), v in E.groupby(["model", "fmt"]).size().items()})
    json.dump(out, open(os.path.join(CHK, "r7check_free_early.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


def zr(v):
    r_ = rankdata(v); sd = r_.std()
    return (r_ - r_.mean()) / sd if sd > 0 else None


def xfit_parts(M, rng, nsplit=1000, nperm=20000):
    ks = list(M); n = len(M[ks[0]]["baseline"]); Mn = len(ks)
    ZA, ZG, sel = [], [], {k: [] for k in ks}
    for _ in range(nsplit):
        pr = rng.permutation(n); both = []
        for A, B in ((pr[: n // 2], pr[n // 2:]), (pr[n // 2:], pr[: n // 2])):
            a = [100 * M[k]["baseline"][A].mean() for k in ks]
            best = [max(PERT, key=lambda c: M[k][c][A].mean()) for k in ks]
            g = [100 * (M[k][cb][B].mean() - M[k]["baseline"][B].mean()) for k, cb in zip(ks, best)]
            both.append((zr(a), zr(g), best))
        if all(z is not None for t3 in both for z in t3[:2]):
            for za, zg, best in both:
                ZA.append(za); ZG.append(zg)
                for k, cb in zip(ks, best):
                    sel[k].append(cb)
    ZA, ZG = np.array(ZA), np.array(ZG); K = len(ZA)
    W = ZA.T @ ZG / (K * Mn); T0 = float(np.trace(W))
    null = np.array([W[np.arange(Mn), rng.permutation(Mn)].sum() for _ in range(nperm)])
    p = float((np.sum(np.abs(null) >= abs(T0) - 1e-12) + 1) / (nperm + 1))
    abar, gbar = ZA.mean(0), ZG.mean(0)
    return dict(n_models=Mn, mean_rho=T0, perm_p=p, null_sd=float(null.std()), z=T0 / float(null.std()),
                rms_abar=float(np.sqrt((abar ** 2).mean())), rms_gbar=float(np.sqrt((gbar ** 2).mean())),
                rho_abar_gbar=float(np.corrcoef(abar, gbar)[0, 1]),
                sel_same_share=float(np.mean([pd.Series(v).value_counts(normalize=True).iloc[0] for v in sel.values()])))


def part_b():
    rng = np.random.default_rng(2071); out = {}
    for fmt in ("bf16", "nf4"):
        for t in TASKS:
            M = {m: correct_matrix(load(m, fmt, t, "disc"), ["baseline"] + PERT)[0] for m in REL15}
            out[f"{fmt}_{t}"] = xfit_parts(M, rng)
        ks = [k for k in out if k.startswith(fmt + "_")]
        for k, ph in zip(ks, holm([out[k]["perm_p"] for k in ks])):
            out[k]["perm_p_holm"] = float(ph)
    json.dump(out, open(os.path.join(CHK, "r7check_xfit.json"), "w"), indent=1)
    print(pd.DataFrame(out).T.round(4).to_string())


def auc_ci(y, s, clusters, B, seed=7):
    y, s, clusters = np.asarray(y), np.asarray(s, float), np.asarray(clusters)
    a = roc_auc_score(y, s)
    u, inv = np.unique(clusters, return_inverse=True)
    rows = [np.flatnonzero(inv == k) for k in range(len(u))]
    r = np.random.default_rng(seed); vals = []
    for _ in range(B):
        idx = np.concatenate([rows[k] for k in r.integers(0, len(u), len(u))])
        if y[idx].min() != y[idx].max():
            vals.append(roc_auc_score(y[idx], s[idx]))
    return float(a), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def part_c():
    rows = []
    def add(kind, fmt, model, task, y, s, cl, B0):
        a, lo0, hi0 = auc_ci(y, s, cl, B0)
        _, lo1, hi1 = auc_ci(y, s, cl, 10000, seed=71)
        rows.append(dict(kind=kind, fmt=fmt, model=model, task=task, auc=a, B_paper=B0, lo_paper=lo0, hi_paper=hi0,
                         lo_10k=lo1, hi_10k=hi1))
    for fmt in ("bf16", "nf4"):
        PF, PM, PI = [], [], []
        per = {}
        for m in CORE:
            for t in TASKS:
                d = load(m, fmt, t, "disc"); b0 = d[d.cond == "baseline"].set_index("idx")
                F, Mg, I = [], [], []
                for c in PERT:
                    x = d[d.cond == c].set_index("idx").reindex(b0.index)
                    F += (x.pred != b0.pred).astype(int).tolist(); Mg += (-b0.margin).tolist(); I += [str(i) for i in b0.index]
                per[(m, t)] = (F, Mg, I)
                add("flip_model_task", fmt, m, t, F, Mg, [f"{t}|{i}" for i in I], 1000)
                PF += F; PM += Mg; PI += [f"{t}|{i}" for i in I]
        for t in TASKS:
            F = sum([per[(m, t)][0] for m in CORE], []); Mg = sum([per[(m, t)][1] for m in CORE], [])
            I = sum([per[(m, t)][2] for m in CORE], [])
            add("flip_task", fmt, "all3", t, F, Mg, I, 500)
        add("flip_pooled", fmt, "all3", "all", PF, PM, PI, 1000)
    for t in TASKS:
        for m in CORE:
            Y, S, C = [], [], []
            for sset in ("disc", "rep"):
                a, b = load(m, "bf16", t, sset), load(m, "nf4", t, sset)
                if a is None or b is None:
                    continue
                a = a[a.cond == "baseline"].set_index("idx"); b = b[b.cond == "baseline"].set_index("idx")
                j = a[["pred", "margin"]].join(b[["pred"]], rsuffix="_nf4", how="inner")
                Y += (j.pred != j.pred_nf4).astype(float).tolist(); S += (-j.margin).tolist()
                C += [f"{sset}|{i}" for i in j.index]
            add("format_model_task", "bf16_vs_nf4", m, t, Y, S, C, 1000)
    R = pd.DataFrame(rows)
    for c in ("lo", "hi"):
        R[f"d_{c}"] = R[f"{c}_10k"] - R[f"{c}_paper"]
        R[f"same2_{c}"] = R[f"{c}_10k"].round(2) == R[f"{c}_paper"].round(2)
    R.to_csv(os.path.join(CHK, "r7check_boot_precision.csv"), index=False)
    print(R.round(4).to_string())
    for k, g in R.groupby("kind"):
        print(k, "max |d|", round(float(g[["d_lo", "d_hi"]].abs().max().max()), 4), "min lo_paper", round(g.lo_paper.min(), 4),
              "min lo_10k", round(g.lo_10k.min(), 4), "all same at 2 dec", bool(g.same2_lo.all() and g.same2_hi.all()))


def part_d():
    tests = {}
    for m, lays in (("llama31-8b-it", ("pre",)), ("gemma2-9b-it", ("mid", "pre"))):
        for fmt in ("bf16", "nf4"):
            d = pd.DataFrame([json.loads(l) for l in open(os.path.join(RES, m, fmt, "mnli_disc_mask.jsonl"))])
            P = d.pivot(index="idx", columns="cond", values="pred")
            ok = P.eq(d.drop_duplicates("idx").set_index("idx").gold.reindex(P.index), axis=0)
            for lay in lays:
                tests[f"{m}|{fmt}|ctl_{lay}_none_vs_att_first"] = paired(ok, "att_first", f"ctl_{lay}_none")
    ks = list(tests)
    for k, ph in zip(ks, holm([tests[k]["p"] for k in ks])):
        tests[k]["p_holm"] = float(ph)
    json.dump(tests, open(os.path.join(CHK, "r7check_filler.json"), "w"), indent=1)
    for k, v in tests.items():
        print(k, {a: (round(b, 6) if isinstance(b, float) else b) for a, b in v.items()})


if __name__ == "__main__":
    part_a(); part_d(); part_b(); part_c()
