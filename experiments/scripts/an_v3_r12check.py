"""Check after review round 12 (CPU only; writes analysis/checks/r12check_*): do the model-level results depend on the
choice of the 15 instruction-tuned models?

The 15 models of Section 4.4 were chosen before the runs. Qwen 2.5 0.5B and 1.5B Instruct were run only for the scale
ladder. Here both are added (17 models, still ten families), and each is also added alone (16 models).
A  relation of baseline accuracy and largest gain, as in an_v3_rel.relation() and xfit_hp(): in-sample and cross-fitted
   Spearman rho, in pp and on the logit scale (10,000 splits, 100,000 permutations, Holm over the three tasks of a
   format), where the cross-fitted tests use the random streams of the main analysis and the in-sample permutations
   own ones. The rho and the cross-fitted values of the 15 models must equal those of rel_summary.json.
B  the same for the means of the ten families.
C  cross-fitted p-values of the 17 models over 20 further random streams (as an_v3_r8check.part_a, both formats).
D  format interaction (NF4 against bfloat16) and paired baseline changes, as in an_v3_repcheck.part_c, with the two
   models added; Holm over the 27 cells of a model, and over all cells of the 15 or 17 models.
E  ties (added after review round 13): when several perturbations share the largest gain on the selection half, the main
   analysis takes the one listed first. Part E repeats the cross-fitted tests of A with the perturbations in 20 random
   orders, for the 15 and the 17 models, with the random streams of A.
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import an_v3_rel as R
import an_v3_repcheck as C
from an_v3_rel import TASKS
from an_v3_core import load, holm, PERT, OUTD
CHK = os.path.join(OUTD, "checks")
ADD = ["qwen25-1.5b-it", "qwen25-0.5b-it"]
SETS = {"15": R.REL15, "17": R.REL15 + ADD, "16_with_1.5b": R.REL15 + ADD[:1], "16_with_0.5b": R.REL15 + ADD[1:]}
FMTS = ("bf16", "nf4")
R.FAMILY.update({m: "qwen" for m in ADD})
lg = lambda a, m: np.log(np.clip(a / 100, .5 / m, 1 - .5 / m) / (1 - np.clip(a / 100, .5 / m, 1 - .5 / m)))


def mats(fmt, models):
    return {t: {m: R.correct_matrix(load(m, fmt, t, "disc"), ["baseline"] + PERT)[0] for m in models} for t in TASKS}


def one(job):
    """In-sample and cross-fitted statistics of one model set, format, and task."""
    name, fmt, t = job
    M = mats(fmt, SETS[name])[t]; ks = list(M); n = len(M[ks[0]]["baseline"])
    acc = np.array([100 * M[k]["baseline"].mean() for k in ks])
    d = np.array([[100 * (M[k][c].mean() - M[k]["baseline"].mean()) for c in PERT] for k in ks]); gain = d.max(1)
    i = 10 * FMTS.index(fmt) + TASKS.index(t)
    R.rng = np.random.default_rng(6000 + i)
    r0, p0 = R.perm_p(acc, gain); r1, p1 = R.perm_p(acc, lg(acc + gain, n) - lg(acc, n))
    x = R.xfit_hp(M, 4000 + i)
    fams = sorted(set(R.FAMILY[k] for k in ks)); gi = [fams.index(R.FAMILY[k]) for k in ks]
    fm = lambda v: np.array([v[np.array(gi) == j].mean() for j in range(len(fams))])
    rf, pf = R.perm_p(fm(acc), fm(gain)); xf = R.xfit_hp(M, 4300 + i, groups=gi)
    return dict(models=name, n_models=len(ks), fmt=fmt, task=t, rho=r0, p=p0, rho_logit=r1, p_logit=p1,
                xfit=x["x10k_mean"], xfit_q025=x["x10k_q025"], xfit_q975=x["x10k_q975"], p_xfit=x["x10k_perm_p"],
                xfit_logit=x["x10k_logit_mean"], p_xfit_logit=x["x10k_logit_perm_p"], n_families=len(fams),
                rho_family=rf, p_family=pf, xfit_family=xf["x10k_mean"], p_xfit_family=xf["x10k_perm_p"])


def stream(job):
    fmt, s, t = job
    x = R.xfit_hp(mats(fmt, SETS["17"])[t], 7000 + 1000 * FMTS.index(fmt) + 10 * s + TASKS.index(t))
    return dict(fmt=fmt, stream=s, task=t, mean=x["x10k_mean"], p=x["x10k_perm_p"], p_logit=x["x10k_logit_perm_p"])


def order(job):
    name, fmt, s, t = job
    R.PERT = [PERT[k] for k in np.random.default_rng(9000 + s).permutation(len(PERT))]
    x = R.xfit_hp(mats(fmt, SETS[name])[t], 4000 + 10 * FMTS.index(fmt) + TASKS.index(t)); R.PERT = PERT
    return dict(models=name, fmt=fmt, order=s, task=t, mean=x["x10k_mean"], p=x["x10k_perm_p"],
                mean_logit=x["x10k_logit_mean"], p_logit=x["x10k_logit_perm_p"])


def main():
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    with Pool(min(8, os.cpu_count())) as pool:
        A = pd.DataFrame(pool.map(one, [(s, f, t) for s in SETS for f in FMTS for t in TASKS], chunksize=1))
        Z = pd.DataFrame(pool.map(stream, [(f, s, t) for f in FMTS for s in range(20) for t in TASKS], chunksize=1))
        O = pd.DataFrame(pool.map(order, [(n, f, s, t) for n in ("15", "17") for f in FMTS for s in range(20)
                                          for t in TASKS], chunksize=1))
    for c in [c for c in A if c == "p" or c.startswith("p_")]:
        A[c + "_holm"] = A.groupby(["models", "fmt"])[c].transform(lambda v: holm(v.values))
    for c in ("p", "p_logit"):
        Z[c + "_holm"] = Z.groupby(["fmt", "stream"])[c].transform(lambda v: holm(v.values))
        O[c + "_holm"] = O.groupby(["models", "fmt", "order"])[c].transform(lambda v: holm(v.values))
    A.to_csv(os.path.join(CHK, "r12check_relation17.csv"), index=False)
    Z.to_csv(os.path.join(CHK, "r12check_relation17_streams.csv"), index=False)
    O.to_csv(os.path.join(CHK, "r12check_relation17_ties.csv"), index=False)
    ref = json.load(open(os.path.join(OUTD, "rel_summary.json")))["relation15"]
    for _, r in A[A.models == "15"].iterrows():             # the same 15-model values as the main analysis
        q = ref[f"{r.fmt}_{r.task}"]
        assert np.allclose([r.rho, r.rho_logit, r.xfit, r.p_xfit, r.xfit_logit, r.p_xfit_logit],
                           [q["rho"], q["rho_logit"], q["x10k_mean"], q["x10k_perm_p"], q["x10k_logit_mean"],
                            q["x10k_logit_perm_p"]], atol=1e-9), (r.fmt, r.task)
    print("15-model values equal rel_summary.json")
    for n in SETS:
        print("\n==", n); print(A[A.models == n][["fmt", "task", "rho", "p_holm", "rho_logit", "p_logit_holm", "xfit",
              "xfit_q025", "xfit_q975", "p_xfit_holm", "xfit_logit", "p_xfit_logit_holm", "rho_family", "p_family_holm",
              "xfit_family", "p_xfit_family_holm"]].round(4).to_string(index=False))
    print("\n== 17 models, 20 streams (min, mean, max)")
    print(Z.groupby(["fmt", "task"])[["mean", "p_holm", "p_logit_holm"]].agg(["min", "mean", "max"]).round(4).to_string())
    print("\n== 20 random orders of the perturbations (tie rule): min, mean, max")
    print(O.groupby(["models", "fmt", "task"])[["mean", "p_holm", "p_logit_holm"]].agg(["min", "mean", "max"]).round(4).to_string())
    keep, old = C.CH, C.REL15                                # part D with the code of an_v3_repcheck, written elsewhere
    C.CH = os.path.join(CHK, "r12check_tmp"); os.makedirs(C.CH, exist_ok=True); C.REL15 = SETS["17"]
    I, B = C.part_c(); C.REL15 = old
    for f in os.listdir(C.CH):
        os.remove(os.path.join(C.CH, f))
    os.rmdir(C.CH); C.CH = keep
    main15 = I.model.isin(R.REL15).values
    I["p_int_holm_all17"] = holm(I.p_int.values)
    I.loc[main15, "p_int_holm_all15"] = holm(I.p_int.values[main15])
    I.to_csv(os.path.join(CHK, "r12check_interaction17.csv"), index=False)
    B.to_csv(os.path.join(CHK, "r12check_interaction17_baselines.csv"), index=False)
    for lab, J, b in (("15", I[main15], B[B.model.isin(R.REL15)]), ("17", I, B)):
        big = set(b[(b.task == "mnli") & (b.delta.abs() > 10)].model); s = J[J.p_int_holm < .05]
        print(f"\n== interaction, {lab} models: {len(J)} cells, {len(s)} significant within a model, "
              f"{int((s.model.isin(big) & (s.task == 'mnli')).sum())} in models with a MultiNLI change above 10 pp {sorted(big)}; "
              f"Holm over all cells: {int((J['p_int_holm_all' + lab] < .05).sum())}")
        print("baseline changes above 10 pp or significant:")
        print(b[(b.delta.abs() > 10) | (b.p_holm < .05)].round(4).to_string(index=False))
        print("pairs within 2 pp:", int((b.delta.abs() <= 2 + 1e-9).sum()), "of", len(b))
    print("\nadded models, significant cells:"); print(I[(~main15) & (I.p_int_holm < .05)].round(4).to_string(index=False))
    print("\nadded models, baselines:"); print(B[B.model.isin(ADD)].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
