"""Item-level and control analyses of the v3 rerun (run after an_v3_core.py).

A. Flip prediction from baseline confidence (margin, normalized label entropy, baseline correctness), AUROC pooled
   and within task, per model and format; hidden-state drift as a post-hoc correlate (last layer).
B. Controls on the discovery set: five typo seeds (lex_typo = seed 42 and typo_s1..s4), role placement
   (ctx_role at the end, role_first, sys_role, task-matched role for ARC/BBH), MNLI typo decomposition
   (lex_typo, typo_nl, typo_qsame), within-category replicates (struct_inst_repeat vs struct_inst_first,
   instruction_rewrite2 vs instruction_rewrite), content-free calibration (lp_any - cf).
C. Task asymmetry: original MNLI vs format-matched MNLI vs ARC (mean |delta| over the nine perturbations, number of
   Holm-significant effects within each model x format x task family of nine tests), on discovery + replication.
Outputs: analysis_v3/items_summary.json and CSV tables.
"""
import json, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from an_v3_core import load, exact, holm, PERT, CORE_IT, RES, OUTD

TASKS = ["mnli", "bbh_date", "arc"]


def piv(d, col="pred"):
    return d.pivot(index="idx", columns="cond", values=col)


def norm_entropy(lp):
    v = np.array(list(lp.values())); p = np.exp(v - v.max()); p /= p.sum()
    return float(-(p * np.log(p + 1e-30)).sum() / np.log(len(p)))


def delta_cells(d, conds, ref="baseline", lpcol=None):
    """delta (pp) of each condition against `ref`; optional recomputed predictions from a log-prob column."""
    if lpcol is None:
        P = piv(d)
    else:
        P = d.assign(_p=d[lpcol].apply(lambda x: max(x, key=x.get))).pivot(index="idx", columns="cond", values="_p")
    gold = d.drop_duplicates("idx").set_index("idx").gold.reindex(P.index)
    ok = P.eq(gold, axis=0)
    out = {}
    for c in conds:
        if c not in ok:
            continue
        b = int((ok[ref] & ~ok[c]).sum()); h = int((~ok[ref] & ok[c]).sum()); n = len(ok)
        out[c] = dict(delta=100 * (h - b) / n, b=b, c=h, p=exact(b, h), acc=100 * ok[c].mean(), acc_ref=100 * ok[ref].mean())
    return out


def models_done(fmt, task, sset, tag=""):
    out = []
    for m in sorted(os.listdir(RES)):
        if os.path.exists(os.path.join(RES, m, fmt + tag, f"{task}_{sset}.jsonl.done")):
            out.append(m)
    return out


def part_a(S):
    rows = []
    for fmt in ("bf16", "nf4"):
        for m in CORE_IT:
            F, M, E, W, D, T = [], [], [], [], [], []
            for t in TASKS:
                d = load(m, fmt, t, "disc")
                if d is None:
                    continue
                b0 = d[d.cond == "baseline"].set_index("idx")
                ent = b0.lp_any.apply(norm_entropy)
                for c in PERT:
                    x = d[d.cond == c].set_index("idx").reindex(b0.index)
                    f = (x.pred != b0.pred).astype(int)
                    F += f.tolist(); M += (-b0.margin).tolist(); E += ent.tolist()
                    W += (~b0.correct.astype(bool)).astype(int).tolist(); T += [t] * len(f)
                    D += x.drift.apply(lambda v: v[-1] if isinstance(v, list) else np.nan).tolist()
            if not F:
                continue
            F, M, E, W, D, T = map(np.array, (F, M, E, W, D, T))
            r = dict(model=m, fmt=fmt, n=len(F), flips=int(F.sum()), auc_margin=roc_auc_score(F, M),
                     auc_entropy=roc_auc_score(F, E), auc_wrong=roc_auc_score(F, W))
            ok = ~np.isnan(D)
            if ok.sum() and F[ok].min() != F[ok].max():
                r["auc_drift_last"] = roc_auc_score(F[ok], D[ok])
            for t in TASKS:
                k = T == t
                if k.sum() and F[k].min() != F[k].max():
                    r[f"auc_margin_{t}"] = roc_auc_score(F[k], M[k]); r[f"auc_entropy_{t}"] = roc_auc_score(F[k], E[k])
            rows.append(r)
    A = pd.DataFrame(rows); A.to_csv(os.path.join(OUTD, "item_predictors.csv"), index=False)
    S["item_predictors"] = A.round(3).to_dict("records")


def part_b(S):
    rows, seeds, cf = [], [], []
    for fmt in ("bf16", "nf4"):
        for m in sorted(os.listdir(RES)):
            for t in TASKS:
                d = load(m, fmt, t, "disc")
                if d is None:
                    continue
                conds = set(d.cond)
                # typo seeds
                ty = [c for c in ["lex_typo", "typo_s1", "typo_s2", "typo_s3", "typo_s4"] if c in conds]
                if len(ty) == 5:
                    dc = delta_cells(d, ty)
                    v = [dc[c]["delta"] for c in ty]
                    seeds.append(dict(model=m, fmt=fmt, task=t, deltas=[round(x, 2) for x in v], mean=np.mean(v),
                                      sd=np.std(v, ddof=1), n_sig_unadj=int(sum(dc[c]["p"] < .05 for c in ty))))
                # role placement, decomposition, replicates
                extra = [c for c in ["ctx_role", "role_first", "sys_role", "match_role", "match_first", "lex_typo",
                                     "typo_nl", "typo_qsame", "struct_inst_first", "struct_inst_repeat",
                                     "instruction_rewrite", "instruction_rewrite2"] if c in conds]
                for c, v in delta_cells(d, extra).items():
                    rows.append(dict(model=m, fmt=fmt, task=t, cond=c, **v))
                # content-free calibration: subtract the content-free log probabilities of the same condition
                if "cf" in d:
                    x = d.dropna(subset=["cf"]).copy()
                    x["lp_cal"] = [{L: lp[L] - cfv[L] for L in lp} for lp, cfv in zip(x.lp_any, x.cf)]
                    dc0 = delta_cells(x, [c for c in PERT if c in set(x.cond)])
                    dc1 = delta_cells(x, [c for c in PERT if c in set(x.cond)], lpcol="lp_cal")
                    base_raw = next(iter(dc0.values()))["acc_ref"]; base_cal = next(iter(dc1.values()))["acc_ref"]
                    cf.append(dict(model=m, fmt=fmt, task=t, acc_base=base_raw, acc_base_cal=base_cal,
                                   mean_abs_delta=np.mean([abs(v["delta"]) for v in dc0.values()]),
                                   mean_abs_delta_cal=np.mean([abs(v["delta"]) for v in dc1.values()])))
    B = pd.DataFrame(rows)
    if len(B):
        B["p_holm_model"] = np.nan
        for (m, f), g in B.groupby(["model", "fmt"]):
            B.loc[g.index, "p_holm_model"] = holm(g.p)
        B.to_csv(os.path.join(OUTD, "controls.csv"), index=False)
    S["typo_seeds"] = pd.DataFrame(seeds).round(3).to_dict("records")
    S["calibration"] = pd.DataFrame(cf).round(2).to_dict("records")
    if seeds:
        T = pd.DataFrame(seeds)
        S["typo_seed_sd_median"] = T.groupby("model").sd.median().round(2).to_dict()


def part_c(S):
    rows, crows = [], []
    for fmt in ("bf16", "nf4"):
        for m in sorted(os.listdir(RES)):
            for t in ("mnli", "mnli_fm", "arc"):
                ds = [load(m, fmt, t, s) for s in ("disc", "rep")]
                ds = [x for x in ds if x is not None]
                if len(ds) < 2:
                    continue
                d = pd.concat(ds); d = d[d.cond.isin(["baseline"] + PERT)]
                dc = delta_cells(d, PERT)
                p = holm([dc[c]["p"] for c in PERT])
                crows += [dict(model=m, fmt=fmt, task=t, n=d.idx.nunique(), cond=c, delta=dc[c]["delta"], p=dc[c]["p"],
                               p_holm9=float(p[i])) for i, c in enumerate(PERT)]
                rows.append(dict(model=m, fmt=fmt, task=t, n=d.idx.nunique(), acc_base=dc[PERT[0]]["acc_ref"],
                                 mean_abs_delta=np.mean([abs(dc[c]["delta"]) for c in PERT]),
                                 max_gain=max(dc[c]["delta"] for c in PERT), max_harm=min(dc[c]["delta"] for c in PERT),
                                 n_sig=int((p < .05).sum()), n_sig_improve=int(sum((p[i] < .05) and dc[c]["delta"] > 0
                                                                                   for i, c in enumerate(PERT)))))
    C = pd.DataFrame(rows); C.to_csv(os.path.join(OUTD, "task_asymmetry.csv"), index=False)
    pd.DataFrame(crows).to_csv(os.path.join(OUTD, "task_asymmetry_cells.csv"), index=False)
    S["task_asymmetry"] = C.round(2).to_dict("records")


def main():
    S = {}
    part_a(S); part_b(S); part_c(S)
    json.dump(S, open(os.path.join(OUTD, "items_summary.json"), "w"), indent=1, default=float)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(S["item_predictors"]).to_string(index=False))
    print(pd.DataFrame(S["typo_seeds"]).to_string(index=False))
    print(pd.DataFrame(S["calibration"]).to_string(index=False))
    print(pd.DataFrame(S["task_asymmetry"]).to_string(index=False))
    B = pd.read_csv(os.path.join(OUTD, "controls.csv"))
    print(B[["model", "fmt", "task", "cond", "acc_ref", "delta", "b", "c", "p_holm_model"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
