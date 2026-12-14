"""Model-level analyses of the v3 rerun.

A. Baseline fit vs gain over the 15 instruction-tuned models, separately per format and task (discovery set):
   in-sample Spearman rho with a Monte Carlo permutation p, cross-fitted rho over 1,000 random half splits
   (baseline accuracy and best perturbation chosen on one half, gain measured on the other half), and the
   Spearman rho of family means (models of one family averaged) as a check on family clustering, and the same
   in-sample and cross-fitted rho for the gain on the logit scale as a check on the accuracy ceiling. Sensitivity
   check (relation15_mass05): the same statistics without the models whose median baseline label mass on the task
   is below 0.5 (own random stream).
B. Instruction pool: cross-fitted selection of the best of ten instructions (1,000 splits, both directions), effects
   under the selected vs the shared instruction, Holm tests under the full-sample best and the shared instruction,
   every perturbation under every instruction, candidate 0 against the main runs, and a black-box confidence proxy
   (agreement of the ten baseline instructions) next to the margin on the same pairs.
C. Scale ladder (Qwen 2.5, 0.5B-14B), weight-format panel, base models with and without an answer cue, prompts
   without the default system block (summary per configuration; every test with the median label mass of its
   condition in nosys_tests.csv; paired change of the baseline itself in nosys_base). Weight-format panel in
   detail: every test with its effect under the reference format and the format x perturbation interaction in
   formats_tests.csv; paired change of the baseline against the reference format in formats_base.
Outputs: analysis_v3/rel_summary.json and CSV tables.
"""
import json, os
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from an_v3_core import load, exact, holm, signflip_p, PERT, RES, OUTD

REL15 = ["llama31-8b-it", "qwen25-7b-it", "gemma2-9b-it", "llama32-3b-it", "gemma2-2b-it", "qwen25-3b-it",
         "qwen25-14b-it", "mistral-7b-it", "olmo2-7b-it", "olmo2-13b-it", "phi35-mini-it", "falcon3-7b-it",
         "granite31-8b-it", "yi15-9b-it", "smollm2-1.7b-it"]
FAMILY = {m: m.split("-")[0].rstrip("0123456789.") for m in REL15}
FAMILY.update({"llama31-8b-it": "llama", "llama32-3b-it": "llama", "qwen25-7b-it": "qwen", "qwen25-3b-it": "qwen",
               "qwen25-14b-it": "qwen", "gemma2-9b-it": "gemma", "gemma2-2b-it": "gemma", "olmo2-7b-it": "olmo",
               "olmo2-13b-it": "olmo"})
POOL_PERTS = ["lex_typo", "lex_lowercase", "struct_inst_first", "ctx_role", "ctx_irrelevant", "fmt_caps", "fmt_separators"]
TASKS = ["mnli", "bbh_date", "arc"]
rng = np.random.default_rng(2026)


def correct_matrix(d, conds):
    P = d.pivot(index="idx", columns="cond", values="pred")
    gold = d.drop_duplicates("idx").set_index("idx").gold.reindex(P.index)
    return {c: P[c].eq(gold).values.astype(int) for c in conds if c in P}, P


def perm_p(x, y, n=100000):
    """Two-sided permutation p-value of Spearman's rho. The inputs are rounded to nine decimals, so that equal
    accuracy differences that differ only by floating-point error (for example 51/250 - 48/250 and 39/250 - 36/250)
    are ties in the ranks (fixed after internal review round 8)."""
    x, y = np.round(np.asarray(x, float), 9), np.round(np.asarray(y, float), 9)
    r0 = spearmanr(x, y)[0]; cnt = 0
    for _ in range(n):
        cnt += abs(spearmanr(x, rng.permutation(y))[0]) >= abs(r0) - 1e-12
    return r0, (cnt + 1) / (n + 1)


def relation(M, hp_seed=None):
    """Relation of baseline accuracy and largest gain for one format and task. M maps each model to its correctness
    vectors (baseline and the nine perturbations) on the same items."""
    ks = list(M); n = len(M[ks[0]]["baseline"])
    acc = np.array([100 * M[k]["baseline"].mean() for k in ks])
    gain = np.array([max(100 * (M[k][c].mean() - M[k]["baseline"].mean()) for c in PERT) for k in ks])
    r0, p = perm_p(acc, gain)
    # ceiling check: the same gain on the logit scale, logit(acc_best) - logit(acc_base), which removes the bound
    # that a high baseline places on a gain in pp (accuracies clipped to [0.5/n, 1 - 0.5/n])
    lg = lambda a, m: np.log(np.clip(a / 100, .5 / m, 1 - .5 / m) / (1 - np.clip(a / 100, .5 / m, 1 - .5 / m)))
    glog = lg(acc + gain, n) - lg(acc, n)
    r0r, pr_ = perm_p(acc, glog)
    # two-fold cross-fitting over 1,000 random half splits: baseline accuracy and the best perturbation come
    # from one half, the gain of that perturbation from the other half, in both directions; the statistic is
    # the mean rho over all splits and directions. Its permutation p-value applies one permutation of the
    # models to all gain vectors (the same null as the in-sample test, without the selection coupling).
    ZA, ZG, ZGL = [], [], []
    def zr(v):
        r_ = rankdata(np.round(v, 9)); sd = r_.std()     # equal differences are ties, see perm_p
        return (r_ - r_.mean()) / sd if sd > 0 else None
    xs, xr = [], []
    for _ in range(1000):
        pr = rng.permutation(n); both = []
        for A, B in ((pr[: n // 2], pr[n // 2:]), (pr[n // 2:], pr[: n // 2])):
            a = [100 * M[k]["baseline"][A].mean() for k in ks]
            best = [max(PERT, key=lambda c: M[k][c][A].mean()) for k in ks]
            g = [100 * (M[k][cb][B].mean() - M[k]["baseline"][B].mean()) for k, cb in zip(ks, best)]
            gl = [lg(100 * M[k][cb][B].mean(), len(B)) - lg(100 * M[k]["baseline"][B].mean(), len(B))
                  for k, cb in zip(ks, best)]
            both.append((zr(a), zr(g), zr(gl)))
        if all(z is not None for t3 in both for z in t3):
            for za, zg, zgl in both:
                ZA.append(za); ZG.append(zg); ZGL.append(zgl)
            xs.append(np.mean([(za * zg).mean() for za, zg, _ in both]))
            xr.append(np.mean([(za * zgl).mean() for za, _, zgl in both]))
    ZA, ZG, ZGL = np.array(ZA), np.array(ZG), np.array(ZGL)
    K, Mn = ZA.shape
    def xperm(Zg, nperm=20000):
        W = ZA.T @ Zg / (K * Mn); T0 = np.trace(W); cnt = 0
        for _ in range(nperm):
            cnt += abs(W[np.arange(Mn), rng.permutation(Mn)].sum()) >= abs(T0) - 1e-12
        return float(T0), (cnt + 1) / (nperm + 1)
    xmean, xp = xperm(ZG); xrmean, xrp = xperm(ZGL)   # xmean equals np.mean(xs) up to rounding
    fam = pd.DataFrame(dict(f=[FAMILY[k] for k in ks], a=acc, g=gain)).groupby("f").mean()
    res = dict(n_models=len(ks), rho=r0, perm_p=p, xfit_mean=float(np.mean(xs)), xfit_perm_p=xp,
                xfit_logit_perm_p=xrp,
                xfit_q025=float(np.quantile(xs, .025)), xfit_q975=float(np.quantile(xs, .975)),
                xfit_share_neg=float(np.mean(np.array(xs) < 0)),
                rho_family_means=float(spearmanr(fam.a.round(9), fam.g.round(9))[0]), n_families=len(fam),
                rho_logit=r0r, perm_p_logit=pr_, xfit_logit_mean=float(np.mean(xr)),
                xfit_logit_q025=float(np.quantile(xr, .025)), xfit_logit_q975=float(np.quantile(xr, .975)),
                points=[dict(model=k, acc=round(a, 2), max_gain=round(g, 2)) for k, a, g in zip(ks, acc, gain)])
    if hp_seed is not None:
        res.update(xfit_hp(M, hp_seed))
    return res


def xfit_hp(M, seed, nsplit=10000, nperm=100000, groups=None):
    """Cross-fitting as in relation(), with 10,000 random half splits (both directions) and 100,000 permutations, on an
    own random generator (added after internal review round 8: with 1,000 splits and 20,000 permutations, the p-value of the
    MultiNLI bfloat16 relation varied across random streams around 0.05). The 1,000-split keys of relation() are kept
    unchanged, so no other output depends on this addition. Keys x10k_*: mean rho, its 2.5% and 97.5% quantiles over
    the splits, the permutation p-value and the SD of the permutation distribution, the same for the gain on the logit
    scale, and how often each model selects its most frequent perturbation over the selection halves (mean over
    models). With groups (one family index per model), baseline accuracy and held-out gain are averaged over the models
    of each family and the permutations permute the families, as in relation_family()."""
    g = np.random.default_rng(seed)
    ks = list(M); n = len(M[ks[0]]["baseline"]); Mn = len(ks)
    if groups is None:
        U, agg = Mn, lambda v: v
    else:
        U = int(max(groups)) + 1; Gm = np.zeros((U, Mn)); Gm[np.asarray(groups), np.arange(Mn)] = 1
        Gm /= Gm.sum(1, keepdims=True); agg = lambda v: Gm @ v
    C = np.stack([np.stack([M[k][c] for c in ["baseline"] + PERT], axis=1) for k in ks]).astype(float)
    lg = lambda a, m: np.log(np.clip(a / 100, .5 / m, 1 - .5 / m) / (1 - np.clip(a / 100, .5 / m, 1 - .5 / m)))
    def zr(v):
        r_ = rankdata(np.round(v, 9)); sd = r_.std()     # equal differences are ties, see perm_p
        return (r_ - r_.mean()) / sd if sd > 0 else None
    ZA, ZG, ZGL, xs, xr = [], [], [], [], []
    sel = np.zeros((Mn, len(PERT)))
    for _ in range(nsplit):
        pr = g.permutation(n); both = []
        for A, B in ((pr[: n // 2], pr[n // 2:]), (pr[n // 2:], pr[: n // 2])):
            mA, mB = C[:, A, :].mean(1), C[:, B, :].mean(1)
            best = np.argmax(mA[:, 1:], axis=1)            # first maximum, as max(PERT, key=...) in relation()
            gb = mB[np.arange(Mn), 1 + best]
            both.append((zr(agg(100 * mA[:, 0])), zr(agg(100 * (gb - mB[:, 0]))),
                         zr(agg(lg(100 * gb, len(B)) - lg(100 * mB[:, 0], len(B)))), best))
        if all(z is not None for t4 in both for z in t4[:3]):
            for za, zg, zgl, best in both:
                ZA.append(za); ZG.append(zg); ZGL.append(zgl); sel[np.arange(Mn), best] += 1
            xs.append(np.mean([(za * zg).mean() for za, zg, _, _ in both]))
            xr.append(np.mean([(za * zgl).mean() for za, _, zgl, _ in both]))
    ZA, ZG, ZGL = np.array(ZA), np.array(ZG), np.array(ZGL); K = len(ZA)
    def xperm(Zg):
        W = ZA.T @ Zg / (K * U); T0 = float(np.trace(W)); v = []
        for s in range(0, nperm, 10000):
            P = np.argsort(g.random((min(10000, nperm - s), U)), axis=1)
            v.append(W[np.arange(U)[None, :], P].sum(1))
        v = np.concatenate(v)
        return T0, float((np.sum(np.abs(v) >= abs(T0) - 1e-12) + 1) / (nperm + 1)), float(v.std())
    m0, p0, sd0 = xperm(ZG); m1, p1, sd1 = xperm(ZGL)
    return dict(x10k_nsplit=len(xs), x10k_nperm=nperm, x10k_mean=m0, x10k_q025=float(np.quantile(xs, .025)),
                x10k_q975=float(np.quantile(xs, .975)), x10k_share_neg=float(np.mean(np.array(xs) < 0)),
                x10k_perm_p=p0, x10k_null_sd=sd0, x10k_logit_mean=m1, x10k_logit_q025=float(np.quantile(xr, .025)),
                x10k_logit_q975=float(np.quantile(xr, .975)), x10k_logit_perm_p=p1, x10k_logit_null_sd=sd1,
                x10k_sel_same_share=float(np.mean(sel.max(1) / sel.sum(1))))


def relation_family(M, nperm=20000):
    """Family-level check of the relation (15 models in ten families): baseline accuracy and largest gain are averaged
    over the models of each family, in-sample and cross-fitted (selection on one half and gain on the other half, per
    model, as in relation()), with permutation p-values that permute the ten families."""
    ks = list(M); n = len(M[ks[0]]["baseline"])
    fams = sorted(set(FAMILY[k] for k in ks)); fi = np.array([fams.index(FAMILY[k]) for k in ks]); F = len(fams)
    def fmean(v):
        v = np.asarray(v, float)
        return np.array([v[fi == j].mean() for j in range(F)])
    def zr(v):
        r_ = rankdata(np.round(v, 9)); sd = r_.std()     # equal differences are ties, see perm_p
        return (r_ - r_.mean()) / sd if sd > 0 else None
    acc = np.array([100 * M[k]["baseline"].mean() for k in ks])
    gain = np.array([max(100 * (M[k][c].mean() - M[k]["baseline"].mean()) for c in PERT) for k in ks])
    r0, p = perm_p(fmean(acc), fmean(gain))
    ZA, ZG, xs = [], [], []
    for _ in range(1000):
        pr = rng.permutation(n); both = []
        for A, B in ((pr[: n // 2], pr[n // 2:]), (pr[n // 2:], pr[: n // 2])):
            a = [100 * M[k]["baseline"][A].mean() for k in ks]
            best = [max(PERT, key=lambda c: M[k][c][A].mean()) for k in ks]
            g = [100 * (M[k][cb][B].mean() - M[k]["baseline"][B].mean()) for k, cb in zip(ks, best)]
            both.append((zr(fmean(a)), zr(fmean(g))))
        if all(z is not None for t2 in both for z in t2):
            for za, zg in both:
                ZA.append(za); ZG.append(zg)
            xs.append(np.mean([(za * zg).mean() for za, zg in both]))
    ZA, ZG = np.array(ZA), np.array(ZG); K = len(ZA)
    W = ZA.T @ ZG / (K * F); T0 = np.trace(W); cnt = 0
    for _ in range(nperm):
        cnt += abs(W[np.arange(F), rng.permutation(F)].sum()) >= abs(T0) - 1e-12
    return dict(n_families=F, rho_family=float(r0), perm_p_family=p, xfit_family_mean=float(np.mean(xs)),
                xfit_family_trace=float(T0), xfit_family_perm_p=(cnt + 1) / (nperm + 1),
                xfit_family_q025=float(np.quantile(xs, .025)), xfit_family_q975=float(np.quantile(xs, .975)))


def part_a(S):
    global rng
    out, allM, low = {}, {}, {}
    for fmt in ("bf16", "nf4"):
        for t in TASKS:
            M = {}
            for m in REL15:
                d = load(m, fmt, t, "disc")
                if d is not None:
                    M[m] = correct_matrix(d, ["baseline"] + PERT)[0]
                    if "mass_any" in d and d[d.cond == "baseline"].mass_any.median() < 0.5:
                        low.setdefault((fmt, t), []).append(m)
            if len(M) < 5:
                continue
            allM[(fmt, t)] = M
            out[f"{fmt}_{t}"] = relation(M, hp_seed=4000 + 10 * ("bf16", "nf4").index(fmt) + TASKS.index(t))
        ks_f = [k for k in out if k.startswith(fmt + "_")]     # Holm over the tasks of one format
        if ks_f:
            for k, ph in zip(ks_f, holm([out[k]["perm_p"] for k in ks_f])):
                out[k]["perm_p_holm"] = float(ph)
            for k, ph in zip(ks_f, holm([out[k]["perm_p_logit"] for k in ks_f])):
                out[k]["perm_p_logit_holm"] = float(ph)
            for key in ("x10k_perm_p", "x10k_logit_perm_p"):
                for k, ph in zip(ks_f, holm([out[k][key] for k in ks_f])):
                    out[k][key + "_holm"] = float(ph)
    S["relation15"] = out
    # sensitivity check: the same relation without the models whose median baseline label mass on the task is below
    # 0.5, where the letter scores may not reflect the answer of the model. It runs on its own random stream, so the
    # results above and part B do not depend on it.
    main_rng, rng = rng, np.random.default_rng(2027)
    sens = {}
    for (fmt, t), M in allM.items():
        ex = low.get((fmt, t), [])
        if ex and len(M) - len(ex) >= 5:
            r = relation({m: v for m, v in M.items() if m not in ex},
                         hp_seed=4100 + 10 * ("bf16", "nf4").index(fmt) + TASKS.index(t)); r["excluded"] = ex
            # Holm over the three tasks: this task without the excluded models, the other two tasks with all models
            others = [out[f"{fmt}_{u}"] for u in TASKS if u != t and f"{fmt}_{u}" in out]
            for key in ("x10k_perm_p", "x10k_logit_perm_p"):
                r[key + "_holm"] = float(holm([r[key]] + [o[key] for o in others])[0])
            sens[f"{fmt}_{t}"] = r
    rng = main_rng
    S["relation15_mass05"] = sens
    # family-level check (ten family means, in-sample and cross-fitted) and a check without SmolLM2 on MultiNLI, whose
    # bfloat16 baseline labels are the noisiest of all models (9.3% change outside the batch). Own random streams, so
    # the results above and part B do not depend on them. Holm over the three tasks of a format; for the SmolLM2
    # check, Holm over MultiNLI without SmolLM2 and the unchanged BBH and ARC results.
    main_rng = rng
    rng = np.random.default_rng(2030)
    fam = {}
    for fmt in ("bf16", "nf4"):
        ks_f = [f"{fmt}_{t}" for t in TASKS if (fmt, t) in allM]
        for k in ks_f:
            Mf = allM[(fmt, k[len(fmt) + 1:])]; fam[k] = relation_family(Mf)
            names = sorted(set(FAMILY[q] for q in Mf))
            x = xfit_hp(Mf, 4300 + 10 * ("bf16", "nf4").index(fmt) + TASKS.index(k[len(fmt) + 1:]),
                        groups=[names.index(FAMILY[q]) for q in Mf])
            fam[k].update({q.replace("x10k_", "x10k_family_"): v for q, v in x.items() if "logit" not in q})
        for key in ("perm_p_family", "xfit_family_perm_p", "x10k_family_perm_p"):
            for k, ph in zip(ks_f, holm([fam[k][key] for k in ks_f])):
                fam[k][key + "_holm"] = float(ph)
    S["relation15_family"] = fam
    rng = np.random.default_rng(2031)
    nos = {}
    for fmt in ("bf16", "nf4"):
        M = allM.get((fmt, "mnli"))
        if M and "smollm2-1.7b-it" in M:
            r = relation({m: v for m, v in M.items() if m != "smollm2-1.7b-it"}, hp_seed=4200 + 10 * ("bf16", "nf4").index(fmt))
            r["excluded"] = ["smollm2-1.7b-it"]
            others = [out[f"{fmt}_{t}"] for t in TASKS[1:] if f"{fmt}_{t}" in out]
            for key in ("perm_p", "xfit_perm_p", "perm_p_logit", "xfit_logit_perm_p", "x10k_perm_p", "x10k_logit_perm_p"):
                r[key + "_holm"] = float(holm([r[key]] + [o[key] for o in others])[0])
            nos[f"{fmt}_mnli"] = r
    S["relation15_no_smollm2"] = nos
    rng = main_rng


def part_b(S):
    """Instruction pool (discovery set, three core instruction models, candidate 0 = shared instruction).
    Cross-fitting as in relation(): 1,000 random half splits, both directions. The instruction with the best baseline
    accuracy on one half is selected (ties: lowest index), and its accuracy and the effects of the seven automatic
    perturbations are measured on the other half, next to the shared instruction on the same half; the largest gain and
    harm also come with the edit chosen on the selection half (*_xfit keys), as in relation(). Outputs:
    pool_effects.csv, every perturbation under every instruction (exact McNemar test); pool_tests.csv, Holm over the
    63 tests of a format under the shared and under the full-sample best instruction; pool_cand0.csv, candidate 0
    against the main run (same prompts, other batches): changed predictions and the effect in both runs; black-box
    proxy, AUROC of the negated agreement of the ten baseline instructions for the flips under the seven perturbations
    of candidate 0, with the negated margin of candidate 0 on the same pairs."""
    res, tests, every, proxy, effs, c0 = [], [], [], [], [], []
    for fmt in ("bf16", "nf4"):
        for m in ("llama31-8b-it", "qwen25-7b-it", "gemma2-9b-it"):
            for t in TASKS:
                fn = os.path.join(RES, m, f"{fmt}_pool", f"{t}_disc.jsonl")
                if not os.path.exists(fn + ".done"):
                    continue
                d = pd.DataFrame([json.loads(l) for l in open(fn)])
                P = d.pivot(index="idx", columns="cond", values="pred")
                Mg = d.pivot(index="idx", columns="cond", values="margin")
                gold = d.drop_duplicates("idx").set_index("idx").gold.reindex(P.index)
                C = {c: P[c].eq(gold).values.astype(int) for c in P}
                K = 10; n = len(P)
                acc = np.array([100 * C[f"p{k}_baseline"].mean() for k in range(K)])
                sel, sh, d0, ds, k0, g0, gs, h0, hs = [], [], [], [], [], [], [], [], []
                for _ in range(1000):
                    pr = rng.permutation(n)
                    for A, B in ((pr[: n // 2], pr[n // 2:]), (pr[n // 2:], pr[: n // 2])):
                        k = int(np.argmax([C[f"p{j}_baseline"][A].mean() for j in range(K)]))
                        k0.append(k == 0)
                        sel.append(100 * C[f"p{k}_baseline"][B].mean()); sh.append(100 * C["p0_baseline"][B].mean())
                        d0.append([100 * (C[f"p0_{c}"][B].mean() - C["p0_baseline"][B].mean()) for c in POOL_PERTS])
                        ds.append([100 * (C[f"p{k}_{c}"][B].mean() - C[f"p{k}_baseline"][B].mean()) for c in POOL_PERTS])
                        # largest gain and largest harm with the edit chosen on the selection half A and measured on
                        # B, as in relation(): no order-statistic bias from a maximum taken on the held-out half
                        for kk, G, H in ((0, g0, h0), (k, gs, hs)):
                            eA = [C[f"p{kk}_{c}"][A].mean() - C[f"p{kk}_baseline"][A].mean() for c in POOL_PERTS]
                            cg, ch = POOL_PERTS[int(np.argmax(eA))], POOL_PERTS[int(np.argmin(eA))]
                            G.append(100 * (C[f"p{kk}_{cg}"][B].mean() - C[f"p{kk}_baseline"][B].mean()))
                            H.append(100 * (C[f"p{kk}_{ch}"][B].mean() - C[f"p{kk}_baseline"][B].mean()))
                d0, ds = np.array(d0), np.array(ds)
                res.append(dict(model=m, fmt=fmt, task=t, acc_shared=acc[0], acc_best_full=acc.max(),
                                best_full=int(np.argmax(acc)), acc_min=acc.min(), rank_shared=int((acc > acc[0]).sum()) + 1,
                                heldout_selected=np.mean(sel), heldout_shared=np.mean(sh), share_selected_shared=np.mean(k0),
                                shared_mean_delta=d0.mean(), selected_mean_delta=ds.mean(),
                                shared_max_gain=d0.max(1).mean(), selected_max_gain=ds.max(1).mean(),
                                shared_max_harm=d0.min(1).mean(), selected_max_harm=ds.min(1).mean(),
                                shared_gain_xfit=np.mean(g0), selected_gain_xfit=np.mean(gs),
                                shared_harm_xfit=np.mean(h0), selected_harm_xfit=np.mean(hs)))
                for k in range(K):     # every perturbation under every instruction
                    for c in POOL_PERTS:
                        b0, pc = C[f"p{k}_baseline"], C[f"p{k}_{c}"]
                        b = int(((b0 == 1) & (pc == 0)).sum()); h = int(((b0 == 0) & (pc == 1)).sum())
                        effs.append(dict(fmt=fmt, model=m, task=t, cand=k, cond=c, n=n, acc_base=acc[k],
                                         delta=100 * (h - b) / n, b=b, c=h, p=exact(b, h),
                                         flip=100 * float((P[f"p{k}_{c}"] != P[f"p{k}_baseline"]).mean())))
                # candidate 0 repeats the prompts of the main run in other batches
                dm = pd.DataFrame([json.loads(l) for l in open(os.path.join(RES, m, fmt, f"{t}_disc.jsonl"))])
                Pm = dm.pivot(index="idx", columns="cond", values="pred").reindex(P.index)
                gm = dm.drop_duplicates("idx").set_index("idx").gold.reindex(P.index)
                assert gm.equals(gold) and Pm[["baseline"] + POOL_PERTS].notna().all().all(), (m, fmt, t)
                Cm = {c: Pm[c].eq(gm).values.astype(int) for c in ["baseline"] + POOL_PERTS}
                for c in ["baseline"] + POOL_PERTS:
                    row = dict(fmt=fmt, model=m, task=t, cond=c, n=n, changed=int((Pm[c].values != P[f"p0_{c}"].values).sum()))
                    if c != "baseline":
                        row.update(delta_main=100 * (Cm[c].mean() - Cm["baseline"].mean()),
                                   delta_pool=100 * (C[f"p0_{c}"].mean() - C["p0_baseline"].mean()))
                    c0.append(row)
                kb = int(np.argmax(acc))
                for lab, k in (("shared", 0), ("best", kb)):
                    for c in POOL_PERTS:
                        b0, pc = C[f"p{k}_baseline"], C[f"p{k}_{c}"]
                        b = int(((b0 == 1) & (pc == 0)).sum()); h = int(((b0 == 0) & (pc == 1)).sum())
                        tests.append(dict(fmt=fmt, model=m, task=t, ref=lab, cand=k, cond=c, delta=100 * (h - b) / n, p=exact(b, h)))
                for k in range(K):     # every instruction as baseline
                    dk = [100 * (C[f"p{k}_{c}"].mean() - C[f"p{k}_baseline"].mean()) for c in POOL_PERTS]
                    every.append(dict(fmt=fmt, model=m, task=t, cand=k, acc=acc[k], mean_delta=np.mean(dk), max_gain=max(dk)))
                # black-box proxy: agreement of the ten baseline instructions on each item
                B0 = P[[f"p{k}_baseline" for k in range(K)]]
                agree = B0.apply(lambda r: r.value_counts().iloc[0] / K, axis=1).values
                F = np.concatenate([(P[f"p0_{c}"] != P["p0_baseline"]).values.astype(int) for c in POOL_PERTS])
                proxy.append(dict(fmt=fmt, model=m, task=t, F=F.tolist(), agree=np.tile(agree, len(POOL_PERTS)).tolist(),
                                  negm=np.tile(-Mg["p0_baseline"].values, len(POOL_PERTS)).tolist()))
    if res:
        S["pool"] = pd.DataFrame(res).round(4).to_dict("records")
        pd.DataFrame(effs).to_csv(os.path.join(OUTD, "pool_effects.csv"), index=False)
        Z = pd.DataFrame(c0); Z.to_csv(os.path.join(OUTD, "pool_cand0.csv"), index=False)
        S["pool_cand0"] = {f: dict(max_changed_pct=float((100 * g.changed / g.n).max()),
                                   mean_changed_pct=float((100 * g.changed / g.n).mean()),
                                   max_abs_delta_diff=float((g.delta_pool - g.delta_main).abs().max()))
                           for f, g in Z.groupby("fmt")}
        T = pd.DataFrame(tests)
        for (fmt, ref), g in T.groupby(["fmt", "ref"]):
            T.loc[g.index, "p_holm"] = holm(g.p)
        T.to_csv(os.path.join(OUTD, "pool_tests.csv"), index=False)
        S["pool_holm"] = {f"{f}_{r}": dict(n=len(g), sig=int((g.p_holm < .05).sum()),
                                           improve=int(((g.p_holm < .05) & (g.delta > 0)).sum()))
                          for (f, r), g in T.groupby(["fmt", "ref"])}
        E = pd.DataFrame(every); E.to_csv(os.path.join(OUTD, "pool_every.csv"), index=False)
        S["pool_every_rho"] = {f"{f}_{t}": float(spearmanr(g.acc.round(9), g.max_gain.round(9))[0]) for (f, t), g in E.groupby(["fmt", "task"])}
        pr, prd = {}, {}
        for fmt in ("bf16", "nf4"):
            F = sum([x["F"] for x in proxy if x["fmt"] == fmt], []); A = sum([x["agree"] for x in proxy if x["fmt"] == fmt], [])
            if F and min(F) != max(F):
                pr[fmt] = roc_auc_score(F, -np.array(A))
                Fa, Aa = np.array(F), np.array(A)
                r = dict(proxy=pr[fmt], margin=roc_auc_score(F, sum([x["negm"] for x in proxy if x["fmt"] == fmt], [])),
                         n_pairs=len(F), flips=int(Fa.sum()), share_full_agree=float((Aa == 1).mean()),
                         flip_full_agree=float(Fa[Aa == 1].mean()), flip_other=float(Fa[Aa < 1].mean()))
                for grp, key in (("task", TASKS), ("model", ("llama31-8b-it", "qwen25-7b-it", "gemma2-9b-it"))):
                    for v in key:
                        X = [x for x in proxy if x["fmt"] == fmt and x[grp] == v]
                        Ft = sum([x["F"] for x in X], [])
                        r[f"{v}_proxy"] = roc_auc_score(Ft, -np.array(sum([x["agree"] for x in X], [])))
                        r[f"{v}_margin"] = roc_auc_score(Ft, sum([x["negm"] for x in X], []))
                # 95% percentile intervals from a bootstrap over benchmark items: an item keeps all its pairs (seven
                # perturbations x three models); own random stream, 10,000 resamples (1,000 before internal review round 7)
                X = [x for x in proxy if x["fmt"] == fmt]
                brng = np.random.default_rng(2029)
                bp, bm = [], []
                items = {t: len(x["F"]) // len(POOL_PERTS) for x in X for t in [x["task"]]}
                for _ in range(10000):
                    Fb, Ab, Mb = [], [], []
                    pick = {t: brng.integers(0, nt, nt) for t, nt in items.items()}
                    for x in X:
                        nt = items[x["task"]]
                        idx = np.concatenate([pick[x["task"]] + j * nt for j in range(len(POOL_PERTS))])
                        Fb.append(np.asarray(x["F"])[idx]); Ab.append(np.asarray(x["agree"])[idx]); Mb.append(np.asarray(x["negm"])[idx])
                    Fb, Ab, Mb = np.concatenate(Fb), np.concatenate(Ab), np.concatenate(Mb)
                    bp.append(roc_auc_score(Fb, -Ab)); bm.append(roc_auc_score(Fb, Mb))
                r.update(proxy_ci=[float(np.quantile(bp, .025)), float(np.quantile(bp, .975))],
                         margin_ci=[float(np.quantile(bm, .025)), float(np.quantile(bm, .975))])
                prd[fmt] = r
        S["blackbox_proxy_auc"] = pr; S["blackbox_proxy"] = prd


def per_model_tests(m, fmt, tag="", tasks=TASKS, sset="disc"):
    rows = []
    for t in tasks:
        fn = os.path.join(RES, m, fmt + tag, f"{t}_{sset}.jsonl")
        if not os.path.exists(fn + ".done"):
            continue
        d = pd.DataFrame([json.loads(l) for l in open(fn)])
        C, P = correct_matrix(d, ["baseline"] + PERT)
        n = len(C["baseline"])
        mass_b = float(d[d.cond == "baseline"].mass_any.median()) if "mass_any" in d else np.nan
        mass_all = float(d[d.cond.isin(["baseline"] + PERT)].mass_any.median()) if "mass_any" in d else np.nan
        for c in PERT:
            b = int(((C["baseline"] == 1) & (C[c] == 0)).sum()); h = int(((C["baseline"] == 0) & (C[c] == 1)).sum())
            rows.append(dict(task=t, cond=c, acc_base=100 * C["baseline"].mean(), delta=100 * (h - b) / n,
                             flip=100 * (P[c] != P.baseline).mean(), p=exact(b, h),
                             top_share=100 * P.baseline.value_counts(normalize=True).iloc[0],
                             mass_base=mass_b, mass_all=mass_all))
    R = pd.DataFrame(rows)
    if len(R):
        R["p_holm"] = holm(R.p)
    return R


def summarize_cfg(R):
    agg = dict(acc_base=("acc_base", "first"), top_share=("top_share", "first"),
               mean_abs=("delta", lambda x: np.mean(np.abs(x))), flip=("flip", "mean"))
    if "mass_base" in R:
        agg.update(mass_base=("mass_base", "first"), mass_all=("mass_all", "first"))
    g = R.groupby("task").agg(**agg)
    return dict(tasks=g.round(2).to_dict("index"), n_sig=int((R.p_holm < .05).sum()),
                n_improve=int(((R.p_holm < .05) & (R.delta > 0)).sum()), mean_flip=float(R.flip.mean()))


def part_c(S):
    lad = {}
    for m in ["qwen25-0.5b-it", "qwen25-1.5b-it", "qwen25-3b-it", "qwen25-7b-it", "qwen25-14b-it",
              "qwen25-0.5b-base", "qwen25-1.5b-base", "qwen25-3b-base", "qwen25-7b-base"]:
        for fmt in ("bf16", "nf4"):
            R = per_model_tests(m, fmt)
            if len(R) == 27:
                lad[f"{m}_{fmt}"] = summarize_cfg(R)
    S["ladder"] = lad
    fm = {}
    for m, fmts in (("llama31-8b-it", ["bf16", "fp16", "nf4", "nf4_bf16", "fp4", "int8"]),
                    ("gemma2-9b-it", ["bf16", "fp16", "nf4", "nf4_bf16", "fp4", "int8"]), ("llama31-8b-it-awq", ["awq"]),
                    ("llama31-8b-it-gptq", ["gptq"])):
        for f in fmts:
            R = per_model_tests(m, f)
            if len(R) == 27:
                fm[f"{m}_{f}"] = summarize_cfg(R)
    S["formats"] = fm
    cue, nosys = {}, {}
    for m in ("llama31-8b-base", "qwen25-7b-base", "gemma2-9b-base"):
        for fmt in ("bf16", "nf4"):
            for tag in ("", "_cue"):
                R = per_model_tests(m, fmt, tag)
                if len(R) == 27:
                    cue[f"{m}_{fmt}{tag}"] = summarize_cfg(R)
    for m in ("llama31-8b-it", "qwen25-7b-it"):
        for fmt in ("bf16", "nf4"):
            for tag in ("", "_nosys"):
                R = per_model_tests(m, fmt, tag)
                if len(R) == 27:
                    nosys[f"{m}_{fmt}{tag}"] = summarize_cfg(R)
    S["base_cue"] = cue; S["nosys"] = nosys
    nosys_detail(S)
    formats_detail(S)


def read_run(m, fmt, t):
    return pd.DataFrame([json.loads(l) for l in open(os.path.join(RES, m, fmt, f"{t}_disc.jsonl"))])


def nosys_detail(S):
    """Prompts without the default system block. nosys_tests.csv: every test of the 27-test family of a model,
    format and template setting, with the median label mass of the perturbed condition (mass_cond).
    nosys_base: paired change of the baseline itself when the block is removed (exact McNemar test, Holm over the
    three tasks of a model and format), with the share of changed baseline answers and the median label mass."""
    rows, base = [], []
    for m in ("llama31-8b-it", "qwen25-7b-it"):
        for fmt in ("bf16", "nf4"):
            if not all(os.path.exists(os.path.join(RES, m, fmt + tag, f"{t}_disc.jsonl.done"))
                       for tag in ("", "_nosys") for t in TASKS):
                continue
            D = {(tag, t): read_run(m, fmt + tag, t) for tag in ("", "_nosys") for t in TASKS}
            for tag in ("", "_nosys"):
                R = per_model_tests(m, fmt, tag)
                for t in TASKS:
                    mass = D[(tag, t)].groupby("cond").mass_any.median()
                    R.loc[R.task == t, "mass_cond"] = R.loc[R.task == t, "cond"].map(mass).values
                rows.append(R.assign(model=m, fmt=fmt, system="removed" if tag else "default"))
            bc = []
            for t in TASKS:
                a = D[("", t)].query("cond == 'baseline'").set_index("idx").sort_index()
                b = D[("_nosys", t)].query("cond == 'baseline'").set_index("idx").reindex(a.index)
                ca, cb = a.pred.eq(a.gold).values, b.pred.eq(b.gold).values
                lose, gain = int((ca & ~cb).sum()), int((~ca & cb).sum())
                bc.append(dict(model=m, fmt=fmt, task=t, acc_default=100 * ca.mean(), acc_removed=100 * cb.mean(),
                               delta=100 * (gain - lose) / len(a), b=lose, c=gain, p=exact(lose, gain),
                               changed=100 * float((a.pred.values != b.pred.values).mean()),
                               mass_default=float(a.mass_any.median()), mass_removed=float(b.mass_any.median())))
            for x, q in zip(bc, holm([x["p"] for x in bc])):
                x["p_holm"] = float(q)
            base += bc
    if rows:
        pd.concat(rows).to_csv(os.path.join(OUTD, "nosys_tests.csv"), index=False)
        S["nosys_base"] = pd.DataFrame(base).round(6).to_dict("records")


PANEL = {"llama31-8b-it": [("llama31-8b-it", f) for f in ("fp16", "nf4", "nf4_bf16", "fp4", "int8")]
                          + [("llama31-8b-it-awq", "awq"), ("llama31-8b-it-gptq", "gptq")],
         "gemma2-9b-it": [("gemma2-9b-it", f) for f in ("fp16", "nf4", "nf4_bf16", "fp4", "int8")]}


def formats_detail(S):
    """Weight-format panel (discovery set). Pairs: every panel format against bfloat16 of the same model, and NF4 with
    bfloat16 compute against NF4 (float16 compute). formats_tests.csv: every test of the 27-test family of the panel
    format (exact McNemar test, Holm over the 27 tests) with the median label mass of the perturbed condition, the
    effect of the same perturbation under the reference format, and the format x perturbation interaction (per item
    d = (pert - base)_format - (pert - base)_reference, exact sign-flip test, Holm over the 27 cells of a model,
    format and reference). The bfloat16 reference has its own 27 rows (ref = none, without interaction columns).
    formats_base: paired change of the baseline against the reference (exact McNemar test,
    Holm over the three tasks of a model, format and reference), with the share of changed baseline answers, the most
    frequent baseline label and its share, and the median label mass in both formats."""
    rows, base = [], []
    for m0, panel in PANEL.items():
        if all(os.path.exists(os.path.join(RES, m0, "bf16", f"{t}_disc.jsonl.done")) for t in TASKS):
            R0 = per_model_tests(m0, "bf16")      # the reference itself (ref = none, no interaction columns)
            for t in TASKS:
                mass = read_run(m0, "bf16", t).groupby("cond").mass_any.median()
                R0.loc[R0.task == t, "mass_cond"] = R0.loc[R0.task == t, "cond"].map(mass).values
            rows.append(R0.assign(model=m0, fmt="bf16", ref="none"))
        for (m, f), (mr, fr) in [(mf, (m0, "bf16")) for mf in panel] + [((m0, "nf4_bf16"), (m0, "nf4"))]:
            if not all(os.path.exists(os.path.join(RES, a, b, f"{t}_disc.jsonl.done"))
                       for a, b in ((m, f), (mr, fr)) for t in TASKS):
                continue
            R = per_model_tests(m, f)
            inter, bc = [], []
            for t in TASKS:
                dq, dr = read_run(m, f, t), read_run(mr, fr, t)
                Cq, Pq = correct_matrix(dq, ["baseline"] + PERT)
                Cr, Pr = correct_matrix(dr, ["baseline"] + PERT)
                assert Pq.index.equals(Pr.index), (m, f, t)
                mass = dq.groupby("cond").mass_any.median()
                R.loc[R.task == t, "mass_cond"] = R.loc[R.task == t, "cond"].map(mass).values
                for c in PERT:
                    dd = (Cq[c] - Cq["baseline"]) - (Cr[c] - Cr["baseline"])
                    inter.append(dict(task=t, cond=c, delta_ref=100 * (Cr[c] - Cr["baseline"]).mean(),
                                      diff=100 * dd.mean(), n_nonzero=int((dd != 0).sum()), p_int=signflip_p(dd)))
                qa, ra = Cq["baseline"] == 1, Cr["baseline"] == 1
                lose, gain = int((ra & ~qa).sum()), int((~ra & qa).sum())
                vc = Pq["baseline"].value_counts(normalize=True)
                bc.append(dict(model=m0, fmt=f, ref=fr, task=t, acc_ref=100 * ra.mean(), acc_fmt=100 * qa.mean(),
                               delta=100 * (gain - lose) / len(qa), b=lose, c=gain, p=exact(lose, gain),
                               changed=100 * float((Pq["baseline"].values != Pr["baseline"].values).mean()),
                               top_label=str(vc.index[0]), top_share=100 * float(vc.iloc[0]),
                               mass_fmt=float(dq[dq.cond == "baseline"].mass_any.median()),
                               mass_ref=float(dr[dr.cond == "baseline"].mass_any.median())))
            I = pd.DataFrame(inter)
            I["p_int_holm"] = holm(I.p_int)
            rows.append(R.merge(I, on=["task", "cond"], validate="one_to_one").assign(model=m0, fmt=f, ref=fr))
            for x, q in zip(bc, holm([x["p"] for x in bc])):
                x["p_holm"] = float(q)
            base += bc
    if rows:
        pd.concat(rows).to_csv(os.path.join(OUTD, "formats_tests.csv"), index=False)
        S["formats_base"] = pd.DataFrame(base).round(6).to_dict("records")


def main():
    S = {}
    part_a(S); part_b(S); part_c(S)
    json.dump(S, open(os.path.join(OUTD, "rel_summary.json"), "w"), indent=1, default=float)
    for k, v in S.get("relation15", {}).items():
        print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if a != "points"})
    for k, v in S.get("relation15_mass05", {}).items():
        print("mass05", k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if a != "points"})
    for k in ("pool", "pool_holm", "pool_every_rho", "blackbox_proxy_auc", "blackbox_proxy", "pool_cand0"):
        if k in S:
            print(k, json.dumps(S[k], default=float)[:1500])
    for k in ("ladder", "formats", "base_cue", "nosys"):
        for a, b in S.get(k, {}).items():
            print(k, a, b["n_sig"], b["n_improve"], round(b["mean_flip"], 2), {t: (v["acc_base"], v["top_share"]) for t, v in b["tasks"].items()})
    for x in S.get("nosys_base", []):
        print("nosys_base", {a: (round(b, 4) if isinstance(b, float) else b) for a, b in x.items()})
    for x in S.get("formats_base", []):
        print("formats_base", {a: (round(b, 4) if isinstance(b, float) else b) for a, b in x.items()})


if __name__ == "__main__":
    main()
