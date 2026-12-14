"""Checks added after internal review round 4 (2026-12-11). Writes only to analysis_v3/checks/; no other output changes.

A. Task asymmetry (as an_v3_items.part_c) on the replication items alone: MNLI, format-matched MNLI, ARC
   (exact McNemar tests, Holm over the nine edits of a model, format, and task).
B. Partial quantization (as an_v3_mech.part_b) on the MNLI replication items alone (Holm over the nine edits of a
   configuration; baseline against bfloat16: Holm over the configurations of a model, separately for accuracy and
   for the share of the most frequent bfloat16 label).
C. Format interaction (NF4 against bfloat16, exact sign-flip test as in the primary analysis) for each of the 15
   instruction models of Section 4.4 on the discovery items, Holm over the 27 cells of a model; and the paired
   change of each baseline (exact McNemar test, Holm over the three tasks of a model).
"""
import json, os
import numpy as np, pandas as pd
from an_v3_core import load, exact, holm, signflip_p, PERT, RES, OUTD

CH = os.path.join(OUTD, "checks"); os.makedirs(CH, exist_ok=True)
REL15 = ["llama31-8b-it", "qwen25-7b-it", "gemma2-9b-it", "llama32-3b-it", "gemma2-2b-it", "qwen25-3b-it",
         "qwen25-14b-it", "mistral-7b-it", "olmo2-7b-it", "olmo2-13b-it", "phi35-mini-it", "falcon3-7b-it",
         "granite31-8b-it", "yi15-9b-it", "smollm2-1.7b-it"]
TASKS = ["mnli", "bbh_date", "arc"]


def done(m, fmt, t, s):
    return os.path.exists(os.path.join(RES, m, fmt, f"{t}_{s}.jsonl.done"))


def okmat(d):
    d = d[d.cond.isin(["baseline"] + PERT)]
    P = d.pivot(index="idx", columns="cond", values="pred")
    gold = d.drop_duplicates("idx").set_index("idx").gold.reindex(P.index)
    return P, P.eq(gold, axis=0)


def effects(ok):
    out = {}
    for c in PERT:
        b = int((ok.baseline & ~ok[c]).sum()); h = int((~ok.baseline & ok[c]).sum())
        out[c] = dict(delta=100 * (h - b) / len(ok), b=b, c=h, p=exact(b, h))
    return out


def part_a():
    rows = []
    for fmt in ("bf16", "nf4"):
        for m in sorted(os.listdir(RES)):
            for t in ("mnli", "mnli_fm", "arc"):
                if not (done(m, fmt, t, "disc") and done(m, fmt, t, "rep")):   # same model set as the pooled analysis
                    continue
                P, ok = okmat(load(m, fmt, t, "rep"))
                e = effects(ok); ph = holm([e[c]["p"] for c in PERT])
                for i, c in enumerate(PERT):
                    rows.append(dict(model=m, fmt=fmt, task=t, n=len(ok), acc_base=100 * ok.baseline.mean(), cond=c,
                                     delta=e[c]["delta"], b=e[c]["b"], c=e[c]["c"], p=e[c]["p"], p_holm9=float(ph[i])))
    A = pd.DataFrame(rows); A.to_csv(os.path.join(CH, "repcheck_task_asymmetry_cells.csv"), index=False)
    return A


def part_b():
    rows = []
    for model in ("llama31-8b-it", "olmo2-7b-it", "gemma2-9b-it"):
        cfgs = [("bf16", "bf16"), ("nf4", "nf4"), ("nf4_bf16", "nf4_bf16")] + \
               [(f"nf4_bf16_p_{p}", f"nf4_bf16 {p}") for p in ("q0", "q1", "q2", "q3", "attn", "mlp")]
        base = {}
        for fmtdir, lab in cfgs:
            if not (done(model, fmtdir, "mnli", "disc") and done(model, fmtdir, "mnli", "rep")):
                continue
            P, ok = okmat(load(model, fmtdir, "mnli", "rep"))
            vc = P.baseline.value_counts()
            r = dict(model=model, config=lab, n=len(P), acc_base=100 * ok.baseline.mean(), top_label=vc.index[0],
                     top_share=100 * vc.iloc[0] / len(P))
            e = effects(ok); ph = holm([e[c]["p"] for c in PERT])
            for i, c in enumerate(PERT):
                r[c] = e[c]["delta"]; r[f"p_holm_{c}"] = float(ph[i])
            base[lab] = (P.baseline, ok.baseline); rows.append(r)
        if "bf16" in base and len(base) > 1:
            pb, okb = base["bf16"]; ref = pb.value_counts().index[0]
            mr = [r for r in rows if r["model"] == model and r["config"] != "bf16"]
            pa, psh = [], []
            for r in mr:
                p1, ok1 = base[r["config"]]
                assert set(p1.index) == set(pb.index), (model, r["config"])
                p1, ok1 = p1.reindex(pb.index), ok1.reindex(pb.index).astype(bool)
                a0, a1 = (pb == ref), (p1 == ref)
                r.update(ref_label=ref, share_ref=100 * a1.mean(), d_acc_vs_bf16=100 * (ok1.mean() - okb.mean()),
                         d_share_vs_bf16=100 * (a1.mean() - a0.mean()), n_changed_vs_bf16=int((p1 != pb).sum()))
                pa.append(exact(int((okb & ~ok1).sum()), int((~okb & ok1).sum())))
                psh.append(exact(int((a0 & ~a1).sum()), int((~a0 & a1).sum())))
            for r, x, y in zip(mr, holm(pa), holm(psh)):
                r["p_holm_acc_vs_bf16"], r["p_holm_share_vs_bf16"] = float(x), float(y)
    B = pd.DataFrame(rows); B.to_csv(os.path.join(CH, "repcheck_partial_quant.csv"), index=False)
    return B


def part_c():
    inter, base = [], []
    for m in REL15:
        if not all(done(m, f, t, "disc") for f in ("bf16", "nf4") for t in TASKS):
            print("missing", m); continue
        rows, bc = [], []
        for t in TASKS:
            Pq, okq = okmat(load(m, "nf4", t, "disc")); Pr, okr = okmat(load(m, "bf16", t, "disc"))
            assert Pq.index.equals(Pr.index), (m, t)
            Cq, Cr = okq.astype(int), okr.astype(int)
            for c in PERT:
                dd = ((Cq[c] - Cq.baseline) - (Cr[c] - Cr.baseline)).values
                rows.append(dict(model=m, task=t, cond=c, delta_bf16=100 * (Cr[c] - Cr.baseline).mean(),
                                 delta_nf4=100 * (Cq[c] - Cq.baseline).mean(), diff=100 * dd.mean(),
                                 n_nonzero=int((dd != 0).sum()), p_int=signflip_p(dd)))
            qa, ra = okq.baseline.values.astype(bool), okr.baseline.values.astype(bool)
            lose, gain = int((ra & ~qa).sum()), int((~ra & qa).sum())
            vq, vr = Pq.baseline.value_counts(normalize=True), Pr.baseline.value_counts(normalize=True)
            bc.append(dict(model=m, task=t, n=len(qa), acc_bf16=100 * ra.mean(), acc_nf4=100 * qa.mean(),
                           delta=100 * (gain - lose) / len(qa), b=lose, c=gain, p=exact(lose, gain),
                           changed=100 * float((Pq.baseline.values != Pr.baseline.values).mean()),
                           top_bf16=f"{vr.index[0]} {100 * vr.iloc[0]:.1f}", top_nf4=f"{vq.index[0]} {100 * vq.iloc[0]:.1f}"))
        I = pd.DataFrame(rows); I["p_int_holm"] = holm(I.p_int.values); inter.append(I)
        for x, q in zip(bc, holm([x["p"] for x in bc])):
            x["p_holm"] = float(q)
        base += bc
    I = pd.concat(inter, ignore_index=True); I.to_csv(os.path.join(CH, "interaction15_disc.csv"), index=False)
    Bc = pd.DataFrame(base); Bc.to_csv(os.path.join(CH, "interaction15_baselines.csv"), index=False)
    return I, Bc


def main():
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    A = part_a()
    T = pd.read_csv(os.path.join(OUTD, "task_asymmetry_cells.csv"))
    print("== A. task asymmetry, replication items only (pooled in brackets)")
    for (m, f, t), g in A.groupby(["model", "fmt", "task"]):
        if not m.endswith("-it") or m not in ("llama31-8b-it", "qwen25-7b-it", "gemma2-9b-it"):
            continue
        h = T[(T.model == m) & (T.fmt == f) & (T.task == t)].set_index("cond").reindex(g.cond)
        sig_r = [f"{c}:{d:+.1f}" for c, d, p in zip(g.cond, g.delta, g.p_holm9) if p < .05]
        sig_p = [f"{c}:{d:+.1f}" for c, d, p in zip(h.index, h.delta, h.p_holm9) if p < .05]
        rw = g[g.cond.isin(["lex_rewrite", "instruction_rewrite"])].delta.max()
        print(f"{m:15s} {f:4s} {t:8s} n={g.n.iloc[0]} mean|d|={g.delta.abs().mean():.2f} [{h.delta.abs().mean():.2f}] "
              f"max rewrite={rw:+.1f}\n    sig rep : {sig_r}\n    sig pool: {sig_p}")
    B = part_b()
    Q = pd.read_csv(os.path.join(OUTD, "partial_quant.csv"))
    print("\n== B. partial quantization, MNLI replication items only (pooled in brackets)")
    for _, r in B.iterrows():
        q = Q[(Q.model == r.model) & (Q.config == r.config)].iloc[0]
        sig = [f"{c}:{r[c]:+.1f}" for c in PERT if r[f"p_holm_{c}"] < .05]
        sigq = [f"{c}:{q[c]:+.1f}" for c in PERT if q[f"p_holm_{c}"] < .05]
        extra = ""
        if r.config != "bf16":
            extra = (f" d_acc={r.d_acc_vs_bf16:+.1f} (p={r.p_holm_acc_vs_bf16:.3g}) [{q.d_acc_vs_bf16:+.1f}, p={q.p_holm_acc_vs_bf16:.3g}]"
                     f" d_share={r.d_share_vs_bf16:+.1f} (p={r.p_holm_share_vs_bf16:.3g}) [{q.d_share_vs_bf16:+.1f}, p={q.p_holm_share_vs_bf16:.3g}]")
        print(f"{r.model:14s} {r.config:15s} n={r.n} acc={r.acc_base:.1f} [{q.acc_base:.1f}] top={r.top_label} {r.top_share:.1f} [{q.top_share:.1f}]{extra}"
              f"\n    sig rep : {sig}\n    sig pool: {sigq}")
    I, Bc = part_c()
    print("\n== C. NF4 vs bfloat16 interaction, 15 instruction models, discovery items (Holm over 27 cells of a model)")
    F = pd.read_csv(os.path.join(OUTD, "formats_tests.csv"))
    for m in ("llama31-8b-it", "gemma2-9b-it"):           # validation against the weight-format panel (same family)
        x = F[(F.model == m) & (F.fmt == "nf4") & (F.ref == "bf16")].set_index(["task", "cond"])
        y = I[I.model == m].set_index(["task", "cond"]).reindex(x.index)
        assert np.allclose(x.p_int_holm.values, y.p_int_holm.values) and np.allclose(x["diff"].values, y["diff"].values), m
        print("validated against formats_tests.csv:", m)
    for m in REL15:
        g = I[I.model == m]; b = Bc[Bc.model == m]
        if g.empty:
            continue
        sig = [f"{t}/{c}:{d:+.1f}" for t, c, d, p in zip(g.task, g.cond, g["diff"], g.p_int_holm) if p < .05]
        bl = " ".join(f"{t}:{a:.1f}->{q:.1f}({d:+.1f}{'*' if p < .05 else ''})" for t, a, q, d, p in
                      zip(b.task, b.acc_bf16, b.acc_nf4, b.delta, b.p_holm))
        print(f"{m:16s} n_int={len(sig)} {bl}\n    {sig}")


if __name__ == "__main__":
    main()
