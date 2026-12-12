"""Checks after internal review round 8 (CPU only; writes analysis_v3/checks/r8check_*).
A  cross-fitted relation in bfloat16: p-values over 20 random streams, each with 10,000 splits and 100,000 permutations
   (how stable is the decision at 0.05?).
B  filler layouts against the instruction-first prompt on MultiNLI: all 12 comparisons (3 core instruction models,
   2 formats, filler between instruction and body or before the instruction) as one Holm family.
C  flip-prediction AUROC of the margin: item resamples stratified by task against unstratified ones, and margins rounded
   to five decimals against raw differences (ties).
D  free-form agreement per cell outside BBH instruction_rewrite and lex_typo; pool gains with Holm over the 630 tests of
   a format.
E  free-form answers that open with another letter than the constrained prediction: is the free-form letter the single
   most probable first token of the constrained run, or within a small log-probability gap of it?
F  base models: share of (prompt, answer letter) pairs for which each form of the letter is scored, without and with the
   answer cue.
G  agreement with the earlier RTX 3090 implementation (bare-letter predictions, core instruction models, discovery set).
"""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import an_v3_rel as R
from an_v3_rel import TASKS
from an_v3_core import load, exact, holm, PERT, RES, OUTD
from an_v3_pos import label_pos, SOL_CHARS
HOME = os.environ.get("V3HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHK = os.path.join(OUTD, "checks")
CORE = ["llama31-8b-it", "qwen25-7b-it", "gemma2-9b-it"]
jl = lambda fn: [json.loads(l) for l in open(fn)]


def part_a():
    Ms = {t: {m: R.correct_matrix(load(m, "bf16", t, "disc"), ["baseline"] + PERT)[0] for m in R.REL15} for t in TASKS}
    rows = []
    for s in range(20):
        x = {t: R.xfit_hp(Ms[t], 5000 + 10 * s + i) for i, t in enumerate(TASKS)}
        ph = holm([x[t]["x10k_perm_p"] for t in TASKS])
        rows += [dict(stream=s, task=t, mean=x[t]["x10k_mean"], p=x[t]["x10k_perm_p"], p_holm=float(h),
                      null_sd=x[t]["x10k_null_sd"], sel_same=x[t]["x10k_sel_same_share"]) for t, h in zip(TASKS, ph)]
    d = pd.DataFrame(rows); d.to_csv(os.path.join(CHK, "r8check_xfit_streams.csv"), index=False)
    g = d.groupby("task")[["mean", "p", "p_holm", "null_sd", "sel_same"]]
    print(g.agg(["min", "mean", "max"]).round(4).to_string())
    return {t: {c: [float(v[c].min()), float(v[c].mean()), float(v[c].max())] for c in ("mean", "p", "p_holm", "null_sd", "sel_same")}
            for t, v in d.groupby("task")}


def part_b():
    out = {}
    for m in CORE:
        for fmt in ("bf16", "nf4"):
            d = pd.DataFrame(jl(os.path.join(RES, m, fmt, "mnli_disc_mask.jsonl")))
            P = d.pivot(index="idx", columns="cond", values="pred")
            ok = P.eq(d.drop_duplicates("idx").set_index("idx").gold.reindex(P.index), axis=0)
            for lay in ("mid", "pre"):
                a, x = ok["att_first"], ok[f"ctl_{lay}_none"]
                b, c = int((a & ~x).sum()), int((~a & x).sum())
                out[f"{m}|{fmt}|{lay}"] = dict(n=len(ok), acc_first=100 * a.mean(), acc_filler=100 * x.mean(),
                                               delta=100 * (x.mean() - a.mean()), b=b, c=c, p=exact(b, c))
    for k, ph in zip(out, holm([v["p"] for v in out.values()])):
        out[k]["p_holm12"] = float(ph)
    for k, v in out.items():
        print(k, {a: round(b, 5) for a, b in v.items()})
    return out


def auc_ci(y, s, cl, strata=None, B=10000, seed=7):
    y, s, cl = np.asarray(y), np.asarray(s, float), np.asarray(cl)
    u, inv = np.unique(cl, return_inverse=True); rows = [np.flatnonzero(inv == k) for k in range(len(u))]
    if strata is None:
        groups = [np.arange(len(u))]
    else:
        st = np.array([np.asarray(strata)[r[0]] for r in rows]); groups = [np.flatnonzero(st == v) for v in np.unique(st)]
    r = np.random.default_rng(seed); vals = []
    for _ in range(B):
        pick = np.concatenate([g[r.integers(0, len(g), len(g))] for g in groups])
        idx = np.concatenate([rows[k] for k in pick]); vals.append(roc_auc_score(y[idx], s[idx]))
    return float(roc_auc_score(y, s)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def part_c():
    out = {}
    for fmt in ("bf16", "nf4"):
        per = {}
        for m in CORE:
            F, M, I, T = [], [], [], []
            for t in TASKS:
                d = load(m, fmt, t, "disc"); b0 = d[d.cond == "baseline"].set_index("idx")
                for c in PERT:
                    x = d[d.cond == c].set_index("idx").reindex(b0.index)
                    F += (x.pred != b0.pred).astype(int).tolist(); M += (-b0.margin).tolist()
                    I += [f"{t}|{i}" for i in b0.index]; T += [t] * len(b0)
            per[m] = (F, M, I, T)
        per["pooled"] = tuple(sum([per[m][j] for m in CORE], []) for j in range(4))
        for k, (F, M, I, T) in per.items():
            a, lo, hi = auc_ci(F, M, I); _, lo2, hi2 = auc_ci(F, M, I, strata=T)
            out[f"{fmt}|{k}"] = dict(auc=a, auc_round5=float(roc_auc_score(F, np.round(M, 5))), lo=lo, hi=hi,
                                     lo_strat=lo2, hi_strat=hi2)
            print(fmt, k, {q: round(v, 4) for q, v in out[f"{fmt}|{k}"].items()})
    return out


def part_d():
    S = json.load(open(os.path.join(OUTD, "pos_summary.json")))["e9"]
    cells = [dict(model=r["model"], fmt=r["fmt"], task=r["task"], cond=c, agree=100 * v["agree"] / v["n"])
             for r in S for c, v in r["by_cond"].items()]
    D = pd.DataFrame(cells); low = D[D.agree < 90]; rest = D[D.agree >= 90].sort_values("agree")
    print(len(D), "cells; below 90:", low.round(2).to_dict("records")); print("lowest above 90:\n", rest.head(6).round(2).to_string())
    P = pd.read_csv(os.path.join(OUTD, "pool_effects.csv"))
    for f, g in P.groupby("fmt"):
        P.loc[g.index, "p_holm630"] = holm(g.p)
    for k, g in P.groupby(["fmt", "cand"]):
        P.loc[g.index, "p_holm63"] = holm(g.p)
    q = P[(P.fmt == "nf4") & (P.model == "qwen25-7b-it") & (P.p_holm63 < .05)]
    print("pool tests per format", P.groupby("fmt").size().to_dict()); print(q.round(5).to_string())
    P.to_csv(os.path.join(CHK, "r8check_pool_holm630.csv"), index=False)
    return dict(n_cells=len(D), below90=low.to_dict("records"), min_other=rest.iloc[0].to_dict(),
                qwen_nf4=q.to_dict("records"), n_sig630={f: int((g.p_holm630 < .05).sum()) for f, g in P.groupby("fmt")})


def part_e():
    import run_v3 as RV
    from transformers import AutoTokenizer
    data = json.load(open(os.path.join(HOME, "items_v3.json")))["tasks"]; rows = []
    for m in CORE:
        tok = AutoTokenizer.from_pretrained(RV.MODELS[m][0])
        for fmt in ("bf16", "nf4"):
            for t in TASKS:
                labs = {it["idx"]: it["labels"] for it in data[t] if it["set"] == "disc"}
                C = {(r["idx"], r["cond"]): r for r in jl(os.path.join(RES, m, fmt, f"{t}_disc.jsonl"))}
                for f in jl(os.path.join(RES, m, fmt, f"{t}_disc_free.jsonl")):
                    c = C[(f["idx"], f["cond"])]
                    pos = label_pos(f["text"], labs[f["idx"]], t)[1]
                    if f["fpred"] is None or f["fpred"] == c["pred"] or pos is None or pos > 3:
                        continue
                    top = [(tok.decode([i]).strip().strip("("), lp) for i, lp in c["top"]]
                    own = [lp for s, lp in top if s == f["fpred"]]
                    rows.append(dict(model=m, fmt=fmt, task=t, top1_is_free=top[0][0] == f["fpred"],
                                     gap=top[0][1] - max(own) if own else np.nan, margin=c["margin"],
                                     bare=f["fpred"] == c["pred_bare"], top1=top[0][0]))
    E = pd.DataFrame(rows); E.to_csv(os.path.join(CHK, "r8check_free_opening.csv"), index=False)
    g = E[~E.top1_is_free]
    out = dict(n=len(E), top1_is_free=int(E.top1_is_free.sum()), bare=int(E.bare.sum()),
               top1_or_bare=int((E.top1_is_free | E.bare).sum()), other=len(g), gap_median=float(g.gap.median()),
               gap_q90=float(g.gap.quantile(.9)), gap_max=float(g.gap.max()), gap_nan=int(g.gap.isna().sum()),
               share_gap_le_0125=float((g.gap <= .125).mean()), share_gap_le_025=float((g.gap <= .25).mean()),
               by_fmt={f"{a}|{b}": dict(n=len(x), top1=int(x.top1_is_free.sum()), gap_med=float(x[~x.top1_is_free].gap.median()))
                       for (a, b), x in E.groupby(["model", "fmt"])})
    print(json.dumps(out, indent=1)); return out


def part_f():
    import run_v3 as RV
    from transformers import AutoTokenizer
    data = json.load(open(os.path.join(HOME, "items_v3.json")))["tasks"]; out = {}
    for m in ("llama31-8b-base", "qwen25-7b-base", "gemma2-9b-base"):
        for mode, tag in (("std", "bf16"), ("cue", "bf16_cue")):
            sc = RV.V3Scorer.__new__(RV.V3Scorer)
            sc.tok = AutoTokenizer.from_pretrained(RV.MODELS[m][0]); sc.mtype = "base"; sc.mode = mode; sc.dropped = []
            sc.hf = RV.MODELS[m][0]; sc._variants()
            kept, tot = {}, 0
            for t in TASKS + ["mnli_fm"]:
                for sset in ("disc", "rep"):
                    fn = os.path.join(RES, m, tag, f"{t}_{sset}.jsonl")
                    if not os.path.exists(fn):
                        continue
                    its = {it["idx"]: it for it in data[t] if it["set"] == sset}
                    for l in open(fn):
                        r = json.loads(l); it = its[r["idx"]]; mk = sc.mask_for(it["prompts"][r["cond"]])
                        for L in it["labels"]:
                            tot += 1
                            for v, ok in zip(sc.vstr[L], mk[L]):
                                q = v.replace(L, "L"); kept[q] = kept.get(q, 0) + int(ok)
            out[f"{m}|{mode}"] = dict(pairs=tot, **{k: round(100 * v / tot, 3) if tot else None for k, v in kept.items()})
            print(m, mode, out[f"{m}|{mode}"])
    return out


def part_g():
    OLD = os.path.join(HOME, "old", "results_ext"); out = {}
    for m, o in (("llama31-8b-it", "llama3.1-8b-instruct"), ("qwen25-7b-it", "qwen2.5-7b-instruct"), ("gemma2-9b-it", "gemma2-9b-it")):
        for fmt, suf in (("bf16", ""), ("nf4", "-nf4")):
            for t in TASKS:
                old = {(r["idx"], r["cond"]): r for r in jl(os.path.join(OLD, o + suf, f"{t}.jsonl"))}
                J = [(r["pred_bare"], old[(r["idx"], r["cond"])]["pred"]) for r in jl(os.path.join(RES, m, fmt, f"{t}_disc.jsonl"))
                     if (r["idx"], r["cond"]) in old]
                out[f"{m}|{fmt}|{t}"] = dict(n=len(J), agree=100 * float(np.mean([a == b for a, b in J])))
    for f in ("bf16", "nf4"):
        v = [x["agree"] for k, x in out.items() if f"|{f}|" in k]; print(f, "agreement", round(min(v), 2), "to", round(max(v), 2))
    print(json.dumps(out)); return out


if __name__ == "__main__":
    fn = os.path.join(CHK, "r8check.json"); S = json.load(open(fn)) if os.path.exists(fn) else {}
    for p in (sys.argv[1] if len(sys.argv) > 1 else "bdefgac"):
        print(f"=== part {p}", flush=True)
        S[p] = globals()[f"part_{p}"](); json.dump(S, open(fn, "w"), indent=1, default=float)
