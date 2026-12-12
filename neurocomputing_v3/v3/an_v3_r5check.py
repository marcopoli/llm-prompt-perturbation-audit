"""Checks after internal review round 5 (CPU only; writes only to analysis_v3/checks/).

A. Flip prediction within single models: AUROC of the negated baseline margin for the flips under the nine
   perturbations, per core instruction model, format, and task (and over the three tasks), with 95% percentile
   intervals from a bootstrap over benchmark items (all nine pairs of an item stay together; 1,000 resamples).
   The point estimates must equal item_predictors.csv (an_v3_items.part_a).
B. Format change within single models: AUROC of the negated bfloat16 baseline margin for "the NF4 baseline answer
   differs", per model and task (discovery and replication items), with the same item bootstrap. The point
   estimates must equal extra_summary.json format_flip_auc by_model (an_v3_extra).
C. Black-box proxy without the shared instruction: agreement of the nine other pool instructions instead of all ten,
   for the flips under the seven automatic edits of the shared instruction (as in an_v3_rel.part_b). The ten-
   instruction values must equal rel_summary.json blackbox_proxy. Same item bootstrap as an_v3_rel (seed 2029).
D. Instruction pool, MultiNLI: split variability of the held-out largest gain under the shared and under the
   selected instruction (procedure of an_v3_rel.part_b, 1,000 random half splits, both directions, own seed), with
   the share of split directions in which the selected instruction gives the smaller held-out gain.
"""
import json, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from an_v3_core import load, PERT, CORE_IT, RES, OUTD

TASKS = ["mnli", "bbh_date", "arc"]
POOL_PERTS = ["lex_typo", "lex_lowercase", "struct_inst_first", "ctx_role", "ctx_irrelevant", "fmt_caps", "fmt_separators"]
CHK = os.path.join(OUTD, "checks")


def auc_ci(y, s, clusters, B=10000, seed=7):   # 1,000 resamples before internal review round 7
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


def part_a():
    ref = pd.read_csv(os.path.join(OUTD, "item_predictors.csv")).set_index(["model", "fmt"])
    rows = []
    for fmt in ("bf16", "nf4"):
        for m in CORE_IT:
            F, M, T, I = [], [], [], []
            for t in TASKS:
                d = load(m, fmt, t, "disc")
                b0 = d[d.cond == "baseline"].set_index("idx")
                for c in PERT:
                    x = d[d.cond == c].set_index("idx").reindex(b0.index)
                    F += (x.pred != b0.pred).astype(int).tolist(); M += (-b0.margin).tolist()
                    T += [t] * len(b0); I += [f"{t}|{i}" for i in b0.index]
            F, M, T, I = map(np.array, (F, M, T, I))
            a, lo, hi = auc_ci(F, M, I)
            assert abs(a - ref.loc[(m, fmt), "auc_margin"]) < 1e-9, (m, fmt)
            rows.append(dict(model=m, fmt=fmt, task="all", auc=a, lo=lo, hi=hi, n=len(F), flips=int(F.sum())))
            for t in TASKS:
                k = T == t
                a, lo, hi = auc_ci(F[k], M[k], I[k])
                assert abs(a - ref.loc[(m, fmt), f"auc_margin_{t}"]) < 1e-9, (m, fmt, t)
                rows.append(dict(model=m, fmt=fmt, task=t, auc=a, lo=lo, hi=hi, n=int(k.sum()), flips=int(F[k].sum())))
    return pd.DataFrame(rows)


def part_b():
    ref = json.load(open(os.path.join(OUTD, "extra_summary.json")))["format_flip_auc"]
    rows = []
    for t in TASKS:
        for m in CORE_IT:
            Y, S, C = [], [], []
            for sset in ("disc", "rep"):
                a, b = load(m, "bf16", t, sset), load(m, "nf4", t, sset)
                if a is None or b is None:
                    continue
                a = a[a.cond == "baseline"].set_index("idx"); b = b[b.cond == "baseline"].set_index("idx")
                j = a[["pred", "margin"]].join(b[["pred"]], rsuffix="_nf4", how="inner")
                Y += (j.pred != j.pred_nf4).astype(float).tolist(); S += (-j.margin).tolist()
                C += [f"{sset}|{i}" for i in j.index]
            au, lo, hi = auc_ci(Y, S, C)
            assert abs(au - ref[t]["by_model"][m]) < 1e-9, (t, m)
            rows.append(dict(model=m, task=t, auc=au, lo=lo, hi=hi, n=len(Y), changed=int(np.sum(Y))))
    return pd.DataFrame(rows)


def pool_frames(fmt, m, t):
    fn = os.path.join(RES, m, f"{fmt}_pool", f"{t}_disc.jsonl")
    d = pd.DataFrame([json.loads(l) for l in open(fn)])
    P = d.pivot(index="idx", columns="cond", values="pred")
    Mg = d.pivot(index="idx", columns="cond", values="margin")
    gold = d.drop_duplicates("idx").set_index("idx").gold.reindex(P.index)
    return P, Mg, gold


def part_c():
    ref = json.load(open(os.path.join(OUTD, "rel_summary.json")))["blackbox_proxy"]
    out = {}
    for fmt in ("bf16", "nf4"):
        X = []
        for m in ("llama31-8b-it", "qwen25-7b-it", "gemma2-9b-it"):
            for t in TASKS:
                P, Mg, _ = pool_frames(fmt, m, t)
                B10 = P[[f"p{k}_baseline" for k in range(10)]]
                B9 = P[[f"p{k}_baseline" for k in range(1, 10)]]
                a10 = B10.apply(lambda r: r.value_counts().iloc[0] / 10, axis=1).values
                a9 = B9.apply(lambda r: r.value_counts().iloc[0] / 9, axis=1).values
                F = np.concatenate([(P[f"p0_{c}"] != P["p0_baseline"]).values.astype(int) for c in POOL_PERTS])
                X.append(dict(task=t, F=F, a10=np.tile(a10, len(POOL_PERTS)), a9=np.tile(a9, len(POOL_PERTS)),
                              negm=np.tile(-Mg["p0_baseline"].values, len(POOL_PERTS))))
        F = np.concatenate([x["F"] for x in X]); A10 = np.concatenate([x["a10"] for x in X])
        A9 = np.concatenate([x["a9"] for x in X])
        r = dict(proxy10=roc_auc_score(F, -A10), proxy9=roc_auc_score(F, -A9))
        assert abs(r["proxy10"] - ref[fmt]["proxy"]) < 1e-9, fmt
        for t in TASKS:
            Ft = np.concatenate([x["F"] for x in X if x["task"] == t])
            r[f"{t}_proxy10"] = roc_auc_score(Ft, -np.concatenate([x["a10"] for x in X if x["task"] == t]))
            r[f"{t}_proxy9"] = roc_auc_score(Ft, -np.concatenate([x["a9"] for x in X if x["task"] == t]))
            assert abs(r[f"{t}_proxy10"] - ref[fmt][f"{t}_proxy"]) < 1e-9, (fmt, t)
        # item bootstrap as in an_v3_rel.part_b (seed 2029, items resampled per task with all their pairs)
        brng = np.random.default_rng(2029); bp = []
        items = {x["task"]: len(x["F"]) // len(POOL_PERTS) for x in X}
        for _ in range(1000):
            Fb, Ab = [], []
            pick = {t: brng.integers(0, nt, nt) for t, nt in items.items()}
            for x in X:
                nt = items[x["task"]]
                idx = np.concatenate([pick[x["task"]] + j * nt for j in range(len(POOL_PERTS))])
                Fb.append(x["F"][idx]); Ab.append(x["a9"][idx])
            bp.append(roc_auc_score(np.concatenate(Fb), -np.concatenate(Ab)))
        r["proxy9_ci"] = [float(np.quantile(bp, .025)), float(np.quantile(bp, .975))]
        r["share_full_agree9"] = float((A9 == 1).mean())
        out[fmt] = r
    return out


def part_d():
    ref = {(p["model"], p["fmt"], p["task"]): p for p in json.load(open(os.path.join(OUTD, "rel_summary.json")))["pool"]}
    rng = np.random.default_rng(2032); rows = []
    for fmt in ("bf16", "nf4"):
        for m in ("llama31-8b-it", "qwen25-7b-it", "gemma2-9b-it"):
            P, _, gold = pool_frames(fmt, m, "mnli")
            C = {c: P[c].eq(gold).values.astype(int) for c in P}
            n = len(P); g0, gs = [], []
            for _ in range(1000):
                pr = rng.permutation(n)
                for A, B in ((pr[: n // 2], pr[n // 2:]), (pr[n // 2:], pr[: n // 2])):
                    k = int(np.argmax([C[f"p{j}_baseline"][A].mean() for j in range(10)]))
                    for kk, G in ((0, g0), (k, gs)):
                        eA = [C[f"p{kk}_{c}"][A].mean() - C[f"p{kk}_baseline"][A].mean() for c in POOL_PERTS]
                        cg = POOL_PERTS[int(np.argmax(eA))]
                        G.append(100 * (C[f"p{kk}_{cg}"][B].mean() - C[f"p{kk}_baseline"][B].mean()))
            g0, gs = np.array(g0), np.array(gs); rf = ref[(m, fmt, "mnli")]
            rows.append(dict(model=m, fmt=fmt, shared_mean=g0.mean(), shared_ref=rf["shared_gain_xfit"],
                             shared_q025=np.quantile(g0, .025), shared_q975=np.quantile(g0, .975),
                             selected_mean=gs.mean(), selected_ref=rf["selected_gain_xfit"],
                             selected_q025=np.quantile(gs, .025), selected_q975=np.quantile(gs, .975),
                             share_selected_smaller=float((gs < g0).mean()),
                             diff_q025=np.quantile(g0 - gs, .025), diff_q975=np.quantile(g0 - gs, .975)))
    return pd.DataFrame(rows)


def main():
    os.makedirs(CHK, exist_ok=True)
    A = part_a(); A.to_csv(os.path.join(CHK, "r5check_auroc_single_model.csv"), index=False)
    print("A. flips, single models\n", A.round(3).to_string())
    B = part_b(); B.to_csv(os.path.join(CHK, "r5check_format_flip_single_model.csv"), index=False)
    print("B. format change, single models\n", B.round(3).to_string())
    Cx = part_c(); json.dump(Cx, open(os.path.join(CHK, "r5check_proxy_without_shared.json"), "w"), indent=1)
    print("C. proxy\n", json.dumps({f: {k: (round(v, 4) if isinstance(v, float) else [round(u, 4) for u in v])
                                         for k, v in r.items()} for f, r in Cx.items()}, indent=1))
    D = part_d(); D.to_csv(os.path.join(CHK, "r5check_pool_split_quantiles.csv"), index=False)
    print("D. pool MultiNLI splits\n", D.round(2).to_string())


if __name__ == "__main__":
    main()
