"""Core analysis of the v3 rerun: paired effects, confirmatory Holm families per format, replication on the new
items, Tango equivalence, baseline fit and the numerical noise floor.

Conventions: delta = acc(perturbed) - acc(baseline) in percentage points (positive = improvement);
b = items correct at baseline and wrong under the perturbation (harms), c = the reverse (helps);
exact McNemar test = two-sided binomial test of b against b + c; flip = predicted label differs from the
baseline prediction. Primary scoring: lp_any (bare + parenthesized letters); sensitivity: lp_bare.
"""
import json, os, sys, glob
import numpy as np, pandas as pd
from scipy.stats import binomtest, norm, binom

HOME = os.environ.get("V3HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(HOME, "results_v3")
OUTD = os.path.join(HOME, "analysis_v3"); os.makedirs(OUTD, exist_ok=True)
PERT = ["lex_rewrite", "lex_typo", "lex_lowercase", "struct_inst_first", "ctx_role", "ctx_irrelevant",
        "fmt_caps", "fmt_separators", "instruction_rewrite"]
CORE_IT = ["llama31-8b-it", "qwen25-7b-it", "gemma2-9b-it"]
CORE_BASE = ["llama31-8b-base", "qwen25-7b-base", "gemma2-9b-base"]


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (m - k) * p[i])); adj[i] = run
    return adj


def exact(b, c):
    return 1.0 if b + c == 0 else float(binomtest(int(b), int(b + c), 0.5).pvalue)


def tz(b, c, n, D):
    """Tango (1998) score statistic for H0: (b - c)/n = D; q is the closed-form restricted MLE of P(c-type pair)."""
    A = 2 * n; B = -b - c + (2 * n - b + c) * D; C = -c * D * (1 - D)
    q = max((np.sqrt(max(B * B - 4 * A * C, 0.0)) - B) / (2 * A), 0.0)
    num, den = b - c - n * D, n * (2 * q + D * (1 - D))
    if den <= 0:                         # only at b = c = 0 and D = 0: the statistic is 0/0, defined as 0
        return 0.0 if abs(num) < 1e-12 else float(np.sign(num) * np.inf)
    return num / np.sqrt(den)


def tango_ci(b, c, n, level=.95):
    """Tango (1998) score interval for the paired difference (c - b)/n = acc_pert - acc_base, in pp. Inverts the score
    statistic tz (which tests (b - c)/n = D); stays informative when b = c = 0."""
    z = norm.ppf(.5 + level / 2)
    f = lambda D: tz(b, c, n, D)
    def root(target, lo, hi):           # tz is decreasing in D
        for _ in range(100):
            mid = (lo + hi) / 2
            if f(mid) > target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2
    eps = 1e-9
    lo_D = root(z, -1 + eps, 1 - eps)    # D with tz = +z: upper end of (b - c)/n
    hi_D = root(-z, -1 + eps, 1 - eps)   # D with tz = -z
    d1, d2 = sorted((lo_D, hi_D))
    return -100 * d2, -100 * d1          # convert (b - c)/n to (c - b)/n in pp


def tost(b, c, n, m=.02):
    """Tango score TOST for the paired difference (harms - helps)/n within +-m; returns the larger one-sided p."""
    return max(norm.sf(tz(b, c, n, -m)), norm.cdf(tz(b, c, n, m)))


def signflip_p(d):
    """Exact two-sided sign-flip test of sum(d) = 0 for per-item differences d in {-2,...,2} (format x perturbation
    interaction): under H0 each nonzero d_i is +|d_i| or -|d_i| with probability 1/2."""
    d = np.asarray(d, int); a = np.abs(d); s = int(d.sum())
    n1, n2 = int((a == 1).sum()), int((a == 2).sum())
    if n1 + n2 == 0:
        return 1.0
    k1, k2 = np.arange(n1 + 1), np.arange(n2 + 1)
    S = (2 * k1 - n1)[:, None] + 2 * (2 * k2 - n2)[None, :]
    P = binom.pmf(k1, n1, .5)[:, None] * binom.pmf(k2, n2, .5)[None, :]
    return float(min(1.0, P[np.abs(S) >= abs(s)].sum()))


def load(model, fmt, task, sset, tag=""):
    fn = os.path.join(RES, model, fmt + tag, f"{task}_{sset}.jsonl")
    if not os.path.exists(fn + ".done"):
        return None
    return pd.DataFrame([json.loads(l) for l in open(fn)])


def cells(d, rule="any", keep=None):
    pc = "pred" if rule == "any" else "pred_bare"
    piv = d.pivot(index="idx", columns="cond", values=pc)
    gold = d.drop_duplicates("idx").set_index("idx")["gold"].reindex(piv.index)
    ok = piv.eq(gold, axis=0)
    if keep is not None:
        keep[rule] = ok
    mass = d.groupby("cond").mass_any.median()
    out = []
    rng = np.random.default_rng(42)
    B = rng.integers(0, len(ok), size=(2000, len(ok))) if rule == "any" else None
    for c in piv.columns:
        if c == "baseline":
            continue
        b = int((ok.baseline & ~ok[c]).sum()); h = int((~ok.baseline & ok[c]).sum()); n = int(ok[c].notna().sum())
        r = dict(cond=c, n=n, acc_base=100 * ok.baseline.mean(), acc=100 * ok[c].mean(),
                 delta=100 * (h - b) / n, b=b, c=h, flip=100 * (piv[c] != piv.baseline).mean(), p=exact(b, h),
                 mass=float(mass.get(c, np.nan)), mass_base=float(mass.get("baseline", np.nan)))
        r["delta_lo_t"], r["delta_hi_t"] = tango_ci(b, h, n)
        if B is not None:   # paired percentile bootstrap of delta
            dl = 100 * (ok[c].values.astype(float)[B].mean(1) - ok.baseline.values.astype(float)[B].mean(1))
            r["delta_lo"], r["delta_hi"] = np.percentile(dl, [2.5, 97.5])
        out.append(r)
    return out


def label_stats(d):
    x = d[d.cond == "baseline"]
    top = x.pred.value_counts(normalize=True).iloc[0]
    ent = []
    for lp in x.lp_any:
        v = np.array(list(lp.values())); p = np.exp(v - v.max()); p /= p.sum()
        ent.append(float(-(p * np.log(p + 1e-30)).sum() / np.log(len(p))))
    out = dict(acc_base=100 * x.correct.mean(), top_share=100 * top, top_label=x.pred.value_counts().index[0],
               norm_entropy=float(np.mean(ent)), mass_any=float(x.mass_any.median()),
               mass_bare=float(x.mass_bare.median()))
    if "pred_plain" in x:
        y = x.dropna(subset=["pred_plain"])
        if len(y):
            out["noise_flip"] = 100 * float((y.pred != y.pred_plain).mean()); out["noise_n"] = len(y)
            if "lp_any_plain" in y:
                dv = np.concatenate([[abs(a[L] - b[L]) for L in a] for a, b in zip(y.lp_any, y.lp_any_plain)])
                out["noise_lp_med"] = float(np.median(dv)); out["noise_lp_p95"] = float(np.quantile(dv, .95))
    return out


def main():
    rows, base, OK = [], [], {}
    for model in sorted(os.listdir(RES)):
        for fmt in ("bf16", "nf4"):
            for task in ("mnli", "bbh_date", "arc", "mnli_fm"):
                for sset in ("disc", "rep"):
                    d = load(model, fmt, task, sset)
                    if d is None:
                        continue
                    keep = {}
                    for rule in ("any", "bare"):
                        for r in cells(d, rule, keep):
                            rows.append(dict(model=model, fmt=fmt, task=task, set=sset, rule=rule, **r))
                    base.append(dict(model=model, fmt=fmt, task=task, set=sset, **label_stats(d)))
                    for rule, ok in keep.items():
                        OK[(model, fmt, task, sset, rule)] = ok
    C = pd.DataFrame(rows); Bs = pd.DataFrame(base)
    if C.empty:
        print("no finished runs yet"); return
    C["instruct"] = C.model.isin(CORE_IT + [m for m in C.model.unique() if m.endswith("-it")])
    C["p_holm"] = np.nan; C["family"] = ""
    # confirmatory: per format and scoring rule, the 81 instruct x task x perturbation tests on the discovery set
    for fmt in ("bf16", "nf4"):
        for rule in ("any", "bare"):
            m = (C.fmt == fmt) & (C.rule == rule) & (C.set == "disc") & C.model.isin(CORE_IT) & \
                C.task.isin(["mnli", "bbh_date", "arc"]) & C.cond.isin(PERT)
            if m.sum():
                C.loc[m, "p_holm"] = holm(C.loc[m, "p"]); C.loc[m, "family"] = f"confirm81_{fmt}_{rule}"
    # sensitivity: one Holm family over both formats (162 tests per scoring rule)
    C["p_holm162"] = np.nan
    for rule in ("any", "bare"):
        m = C.family.str.startswith("confirm81_") & (C.rule == rule)
        if m.sum():
            C.loc[m, "p_holm162"] = holm(C.loc[m, "p"])
    # equivalence (Tango TOST +-2 pp). With n <= 300 the smallest attainable TOST p (0.0067 at n = 300) is above the
    # first Holm threshold 0.05/81, so on the discovery set it is reported unadjusted; the Holm-corrected
    # equivalence family is the replication set (3 models x MultiNLI/ARC x 9 perturbations per format and rule).
    C["p_tost"] = [tost(b, c, n) for b, c, n in zip(C.b, C.c, C.n)]
    C["p_tost_holm"] = np.nan; C["eq_family"] = ""
    for fmt in ("bf16", "nf4"):
        for rule in ("any", "bare"):
            m = (C.fmt == fmt) & (C.rule == rule) & (C.set == "rep") & C.model.isin(CORE_IT) & \
                C.task.isin(["mnli", "arc"]) & C.cond.isin(PERT)
            if m.sum():
                C.loc[m, "p_tost_holm"] = holm(C.loc[m, "p_tost"]); C.loc[m, "eq_family"] = f"equiv_rep_{fmt}_{rule}"
    # format x perturbation interaction: per item d = (pert - base)_NF4 - (pert - base)_bf16, exact sign-flip test,
    # Holm over the cells of one set and scoring rule (81 on the discovery set, 54 on the replication set)
    inter = []
    for (model, fmt, task, sset, rule), okq in OK.items():
        if fmt != "nf4" or model not in CORE_IT or task not in ("mnli", "bbh_date", "arc"):
            continue
        oka = OK.get((model, "bf16", task, sset, rule))
        if oka is None:
            continue
        idx = okq.index.intersection(oka.index)
        q, a = okq.loc[idx].astype(int), oka.loc[idx].astype(int)
        for c in PERT:
            if c not in q or c not in a:
                continue
            dd = (q[c] - q.baseline) - (a[c] - a.baseline)
            inter.append(dict(model=model, task=task, set=sset, rule=rule, cond=c, n=len(idx),
                              delta_nf4=100 * (q[c] - q.baseline).mean(), delta_bf16=100 * (a[c] - a.baseline).mean(),
                              diff=100 * dd.mean(), n_nonzero=int((dd != 0).sum()), p=signflip_p(dd.values)))
    I = pd.DataFrame(inter)
    if len(I):
        I["p_holm"] = np.nan
        for (sset, rule), g in I.groupby(["set", "rule"]):
            I.loc[g.index, "p_holm"] = holm(g.p)
        I.to_csv(os.path.join(OUTD, "format_interaction.csv"), index=False)
    # replication: discovery-significant MNLI/ARC cells, tested on the new items (Holm within format x rule)
    rep = []
    for fam in [f for f in C.family.unique() if f]:
        sig = C[(C.family == fam) & (C.p_holm < .05) & C.task.isin(["mnli", "arc"])]
        for _, r in sig.iterrows():
            q = C[(C.model == r.model) & (C.fmt == r.fmt) & (C.rule == r.rule) & (C.task == r.task) &
                  (C.set == "rep") & (C.cond == r.cond)]
            if len(q):
                q = q.iloc[0]
                rep.append(dict(family=fam, model=r.model, task=r.task, cond=r.cond, delta_disc=r.delta,
                                delta_disc_lo=r.get("delta_lo_t"), delta_disc_hi=r.get("delta_hi_t"),
                                delta_rep=q.delta, delta_rep_lo=q.get("delta_lo_t"), delta_rep_hi=q.get("delta_hi_t"),
                                n_rep=q.n, b_rep=q.b, c_rep=q.c, p_rep=q.p))
    R = pd.DataFrame(rep)
    if len(R):
        R["p_rep_holm"] = np.nan
        for fam in R.family.unique():
            m = R.family == fam; R.loc[m, "p_rep_holm"] = holm(R.loc[m, "p_rep"])
        R["replicated"] = (np.sign(R.delta_rep) == np.sign(R.delta_disc)) & (R.p_rep_holm < .05)
    C.to_csv(os.path.join(OUTD, "cells.csv"), index=False); Bs.to_csv(os.path.join(OUTD, "baseline_fit.csv"), index=False)
    R.to_csv(os.path.join(OUTD, "replication.csv"), index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 400)
    print(Bs.round(2).to_string(index=False))
    for fam in sorted([f for f in C.family.unique() if f]):
        F = C[C.family == fam]
        print(f"\n{fam}: {len(F)} tests, Holm-significant {int((F.p_holm < .05).sum())} "
              f"(improvements {int(((F.p_holm < .05) & (F.delta > 0)).sum())}), TOST p<0.05 unadjusted {int((F.p_tost < .05).sum())}")
        print(F[F.p_holm < .05][["model", "task", "cond", "acc_base", "delta", "b", "c", "p_holm"]].round(4).to_string(index=False))
    if len(R):
        print("\nreplication:"); print(R.groupby("family").replicated.agg(["sum", "count"]))
    for fam in sorted([f for f in C.eq_family.unique() if f]):
        F = C[C.eq_family == fam]
        print(f"{fam}: {len(F)} tests, equivalent (Holm) {int((F.p_tost_holm < .05).sum())}")
    D = C[C.family.str.startswith("confirm81_")]
    print("discovery TOST unadjusted p<0.05:", D.groupby("family").p_tost.apply(lambda x: int((x < .05).sum())).to_dict())
    print("pooled Holm162 significant:", D.groupby("rule").p_holm162.apply(lambda x: int((x < .05).sum())).to_dict())
    if len(I):
        print("format interaction (Holm):", I.groupby(["set", "rule"]).p_holm.apply(lambda x: int((x < .05).sum())).to_dict())


if __name__ == "__main__":
    main()
