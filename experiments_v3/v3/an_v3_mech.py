"""Mechanism analyses of the v3 rerun.

A. Logit lens at the answer position (bare letters, per layer) for the baseline prompts on the discovery set:
   per layer, the share of items whose top letter (over the item's labels) is each label, the accuracy of the
   per-layer readout, and the layer from which the readout agrees with the final prediction for 90% of items.
   Compared between bfloat16 and NF4 for each model; the NF4 - bf16 difference in the share of the final
   majority label locates where the quantization-induced label prior appears.
B. Partial quantization (E5): MNLI baseline accuracy, top-label share and the nine perturbation effects for each
   configuration (bf16, NF4 with fp16 compute, NF4 with bf16 compute, one layer quarter, attention only, MLP only),
   on discovery + replication items, with Holm-adjusted p-values of the effects (nine per configuration) and the
   paired change of the baseline against bf16 (accuracy and share of the most frequent bf16 label; exact McNemar
   tests, Holm over the configurations of a model).
Outputs: analysis_v3/mech_summary.json, lens_curves.csv, partial_quant.csv
"""
import json, os
import numpy as np, pandas as pd
from an_v3_core import load, exact, holm, PERT, RES, OUTD

LET = "ABCDEF"


def lens_curves(model, fmt, task):
    fn = os.path.join(RES, model, fmt, f"{task}_disc_lens.npz")
    d = load(model, fmt, task, "disc")
    if d is None or not os.path.exists(fn):
        return None
    z = np.load(fn, allow_pickle=True)
    conds = list(z["conds"]); j = conds.index("baseline")
    lens = z["lens"][:, j].astype(np.float32)                # [n, L+1, 6]
    idx = z["idx"]
    b = d[d.cond == "baseline"].set_index("idx").loc[idx]
    labs = b.lp_any.apply(lambda x: list(x.keys())).tolist()
    final = b.pred.values; gold = b.gold.values
    n, L1, _ = lens.shape
    rows = []
    for l in range(L1):
        top = []
        for i in range(n):
            ks = [LET.index(c) for c in labs[i]]
            top.append(labs[i][int(np.argmax(lens[i, l, ks]))])
        top = np.array(top)
        r = dict(model=model, fmt=fmt, task=task, layer=l, acc=100 * np.mean(top == gold),
                 agree_final=100 * np.mean(top == final))
        for c in sorted(set(sum(labs, []))):
            r[f"share_{c}"] = 100 * np.mean(top == c)
        rows.append(r)
    return pd.DataFrame(rows)


def part_a(S):
    curves = []
    for model in sorted(os.listdir(RES)):
        for fmt in ("bf16", "nf4"):
            for task in ("mnli", "bbh_date", "arc"):
                c = lens_curves(model, fmt, task)
                if c is not None:
                    curves.append(c)
    if not curves:
        return
    C = pd.concat(curves); C.to_csv(os.path.join(OUTD, "lens_curves.csv"), index=False)
    summ = []
    for (m, t), g in C.groupby(["model", "task"]):
        if set(g.fmt) != {"bf16", "nf4"}:
            continue
        a, q = g[g.fmt == "bf16"].set_index("layer"), g[g.fmt == "nf4"].set_index("layer")
        lab = max([c for c in a.columns if c.startswith("share_")], key=lambda c: q[c].iloc[-1])  # NF4 majority label
        diff = (q[lab] - a[lab])
        L1 = len(diff)
        first90 = {f: int(next((l for l in x.index if (x.agree_final.loc[l:] >= 90).all()), L1 - 1)) for f, x in (("bf16", a), ("nf4", q))}
        # onset: first layer from which the NF4 - bf16 difference stays at or above half its final value
        fin = diff.iloc[-1]
        onset = next((l for l in diff.index if fin > 0 and (diff.loc[l:] >= 0.5 * fin).all()), None)
        acc_peak_nf4 = q.acc.idxmax()
        summ.append(dict(model=m, task=t, n_layers=L1 - 1, nf4_majority=lab.split("_")[1],
                         share_final_bf16=a[lab].iloc[-1], share_final_nf4=q[lab].iloc[-1],
                         diff_final=fin, onset_layer=onset,
                         acc_final_bf16=a.acc.iloc[-1], acc_final_nf4=q.acc.iloc[-1],
                         acc_peak_nf4=q.acc.max(), layer_acc_peak_nf4=int(acc_peak_nf4),
                         decision_layer_bf16=first90["bf16"], decision_layer_nf4=first90["nf4"]))
    S["lens"] = pd.DataFrame(summ).round(2).to_dict("records")


def part_b(S):
    rows = []
    for model in ("llama31-8b-it", "olmo2-7b-it", "gemma2-9b-it"):
        cfgs = [("bf16", "bf16"), ("nf4", "nf4"), ("nf4_bf16", "nf4_bf16")] + \
               [(f"nf4_bf16_p_{p}", f"nf4_bf16 {p}") for p in ("q0", "q1", "q2", "q3", "attn", "mlp")]
        base = {}                                            # config -> (baseline predictions, baseline correctness)
        for fmtdir, lab in cfgs:
            ds = []
            for s in ("disc", "rep"):
                fn = os.path.join(RES, model, fmtdir, f"mnli_{s}.jsonl")
                if os.path.exists(fn + ".done"):
                    ds.append(pd.DataFrame([json.loads(l) for l in open(fn)]))
            if len(ds) < 2:
                continue
            d = pd.concat(ds); d = d[d.cond.isin(["baseline"] + PERT)]
            P = d.pivot(index="idx", columns="cond", values="pred")
            gold = d.drop_duplicates("idx").set_index("idx").gold.reindex(P.index)
            ok = P.eq(gold, axis=0)
            r = dict(model=model, config=lab, n=len(P), acc_base=100 * ok.baseline.mean(),
                     top_label=P.baseline.value_counts().index[0], top_share=100 * P.baseline.value_counts(normalize=True).iloc[0])
            ps = []
            for c in PERT:
                b = int((ok.baseline & ~ok[c]).sum()); h = int((~ok.baseline & ok[c]).sum())
                r[c] = 100 * (h - b) / len(P); ps.append(exact(b, h))
            ph = holm(ps)
            r["n_sig_improve"] = int(sum(ph[i] < .05 and r[c] > 0 for i, c in enumerate(PERT)))
            r["max_gain"] = max(r[c] for c in PERT)
            for i, c in enumerate(PERT):                      # Holm over the nine perturbations of a configuration
                r[f"p_holm_{c}"] = float(ph[i])
            base[lab] = (P.baseline, ok.baseline)
            rows.append(r)
        # baseline of each configuration against bfloat16 on the same items: accuracy and share of the most frequent
        # bfloat16 baseline label (exact McNemar tests, Holm over the configurations of a model)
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
    if rows:
        B = pd.DataFrame(rows); B.to_csv(os.path.join(OUTD, "partial_quant.csv"), index=False)
        S["partial_quant"] = B.round(2).to_dict("records")


def main():
    S = {}
    part_a(S); part_b(S)
    json.dump(S, open(os.path.join(OUTD, "mech_summary.json"), "w"), indent=1, default=float)
    pd.set_option("display.width", 220)
    if "lens" in S:
        print(pd.DataFrame(S["lens"]).to_string(index=False))
    if "partial_quant" in S:
        print(pd.DataFrame(S["partial_quant"])[["model", "config", "acc_base", "top_label", "top_share", "max_gain",
                                                 "n_sig_improve"]].to_string(index=False))


if __name__ == "__main__":
    main()
