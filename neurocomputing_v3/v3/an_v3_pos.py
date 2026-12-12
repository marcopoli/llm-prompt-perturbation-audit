"""Instruction position (E7) and free-form generation (E9) analyses of the v3 rerun.

E7 (discovery set, instruction models): accuracies per condition; the instruction-first gain
first - last at each filler length k; the share of the instruction-first gain removed by blocking body ->
instruction (mbody) and tail -> instruction (mtail); the matched control masks (mbody vs mfill in the mid and pre
layouts); layer-quarter masks (mbody vs mfill per quarter). Paired exact McNemar tests against the relevant
reference condition, Holm-corrected over all distinct E7 tests of one model x format (33: 7 per task, plus 12 on
MNLI; the k = 0 filler test equals the att_first vs att_last test and is counted once). Also stored: the median
label mass per condition and the agreement of att_last, att_first, att_sandwich with the predictions of the same
prompts in the main run (baseline, struct_inst_first, struct_inst_repeat).
E9: agreement between the free-form answer and the constrained prediction of the core run, share of answers
with no extractable label, and the nine perturbation effects under free-form scoring (Holm within model x format).
Per condition (by_cond, counts): agreement, answers without a label, answers of at most 10 new tokens, unfinished
answers, and "solution first" answers, whose extracted label starts at character 40 or later of the text (the model
works through the task before it states the letter), with the number of these answers that are correct under
free-form and under constrained scoring. The label position is found again with the patterns of
run_v3_free.extract, and the label found must equal the stored one for every answer.
Output: analysis_v3/pos_summary.json (keys e7 and e9)
"""
import json, os, re
import numpy as np, pandas as pd
from an_v3_core import exact, holm, PERT, RES, OUTD, HOME

CORE = ["llama31-8b-it", "qwen25-7b-it", "gemma2-9b-it"]
TASKS = ["mnli", "bbh_date", "arc"]
# answer extraction of run_v3_free.extract (same patterns, same order); used here only to locate the label
PATS = [r"^\s*\**\s*\(?([A-F])\)?(?=[\s\.\):,*]|$)", r"answer(?: is)?\s*[:\-]?\s*\**\s*\(?([A-F])\)?\b",
        r"\(([A-F])\)", r"\b([A-F])\b"]
WORD = re.compile(r"\b(entail\w*|neutral|contradict\w*)\b", re.I)
SOL_CHARS = 40


def label_pos(txt, labels, task):
    """Label and character position of the label that run_v3_free.extract returns for this text."""
    for p in PATS:
        for m in re.finditer(p, txt, flags=re.I if p.startswith("answer") else 0):
            L = m.group(1).upper()
            if L in labels:
                return L, m.start(1)
    if task.startswith("mnli"):
        m = WORD.search(txt)
        if m:
            w = m.group(1).lower()
            return ("A" if w.startswith("entail") else "B" if w == "neutral" else "C"), m.start(1)
    return None, None


def paired(ok, ref, c):
    b = int((ok[ref] & ~ok[c]).sum()); h = int((~ok[ref] & ok[c]).sum())
    return dict(delta=100 * (h - b) / len(ok), b=b, c=h, p=exact(b, h))


def _tests(x, acc, seen=None):
    """Collect every paired-test dict (keys delta, b, c, p) inside a nested E7 result, each object once."""
    seen = set() if seen is None else seen
    if isinstance(x, dict):
        if "p" in x and "b" in x:
            if id(x) not in seen:
                seen.add(id(x)); acc.append(x)
        else:
            for v in x.values():
                _tests(v, acc, seen)
    return acc


def e7(S):
    out = []
    for m in CORE:
        for fmt in ("bf16", "nf4"):
            for t in TASKS:
                fn = os.path.join(RES, m, fmt, f"{t}_disc_mask.jsonl")
                if not os.path.exists(fn + ".done"):
                    continue
                d = pd.DataFrame([json.loads(l) for l in open(fn)])
                P = d.pivot(index="idx", columns="cond", values="pred")
                gold = d.drop_duplicates("idx").set_index("idx").gold.reindex(P.index)
                ok = P.eq(gold, axis=0)
                acc = (100 * ok.mean()).round(2).to_dict()
                r = dict(model=m, fmt=fmt, task=t, acc=acc)
                # median label mass per condition (total probability of all label forms, from lp_any)
                mass = d.lp_any.apply(lambda x: float(np.exp(np.array(list(x.values()), float)).sum()))
                r["mass_median"] = mass.groupby(d.cond).median().round(6).to_dict()
                # agreement of the unmasked reference conditions with the same prompts in the main run
                co = os.path.join(RES, m, fmt, f"{t}_disc.jsonl")
                if os.path.exists(co + ".done"):
                    C = pd.DataFrame([json.loads(l) for l in open(co)])
                    C = C[C.cond.isin(["baseline", "struct_inst_first", "struct_inst_repeat"])]
                    C = C.pivot(index="idx", columns="cond", values="pred").reindex(P.index)
                    r["agree_main"] = {a: float((C[b] == P[a]).mean()) for a, b in
                                       (("att_last", "baseline"), ("att_first", "struct_inst_first"),
                                        ("att_sandwich", "struct_inst_repeat")) if b in C}
                g = acc["att_first"] - acc["att_last"]
                r["first_gain"] = paired(ok, "att_last", "att_first")
                # pos_first_0 / pos_last_0 are the same prompts as att_first / att_last (same batch, identical
                # predictions): the k = 0 test is the first_gain test and enters the Holm family once
                assert (P.pos_first_0 == P.att_first).all() and (P.pos_last_0 == P.att_last).all()
                r["first_gain_k"] = {0: r["first_gain"],
                                     **{k: paired(ok, f"pos_last_{k}", f"pos_first_{k}") for k in (4, 16, 48)}}
                r["sandwich_vs_last"] = paired(ok, "att_last", "att_sandwich")
                for mk in ("mbody", "mtail"):
                    c = f"att_first_{mk}"
                    r[f"{mk}_vs_first"] = paired(ok, "att_first", c)
                    r[f"{mk}_share_removed"] = (acc["att_first"] - acc[c]) / g if abs(g) > 1e-9 else None
                if t == "mnli":
                    for lay in ("mid", "pre"):
                        r[f"ctl_{lay}"] = {mk: paired(ok, f"ctl_{lay}_none", f"ctl_{lay}_{mk}") for mk in ("mbody", "mfill")}
                    r["ranges"] = {q: {mk: paired(ok, "ctl_mid_none", f"rng_q{q}_{mk}") for mk in ("mbody", "mfill")}
                                   for q in range(4)}
                out.append(r)
    for m in CORE:          # Holm over every E7 test of one model x format
        for fmt in ("bf16", "nf4"):
            T = []
            for r in out:
                if r["model"] == m and r["fmt"] == fmt:
                    _tests({k: v for k, v in r.items() if k != "acc"}, T)
            if T:
                for x, ph in zip(T, holm([x["p"] for x in T])):
                    x["p_holm"] = float(ph)
    S["e7"] = out


def e9(S):
    out = []
    data = json.load(open(os.path.join(HOME, "items_v3.json")))["tasks"]
    for m in CORE:
        for fmt in ("bf16", "nf4"):
            for t in TASKS:
                fr = os.path.join(RES, m, fmt, f"{t}_disc_free.jsonl"); co = os.path.join(RES, m, fmt, f"{t}_disc.jsonl")
                if not (os.path.exists(fr + ".done") and os.path.exists(co + ".done")):
                    continue
                F = pd.DataFrame([json.loads(l) for l in open(fr)])
                C = pd.DataFrame([json.loads(l) for l in open(co)])
                C = C[C.cond.isin(["baseline"] + PERT)][["idx", "cond", "pred", "gold"]]
                J = F.merge(C, on=["idx", "cond", "gold"], how="inner")
                r = dict(model=m, fmt=fmt, task=t, n=len(J), agree=100 * (J.fpred == J.pred).mean(),
                         none=100 * J.fpred.isna().mean(), word=100 * (J.how == "word").mean(),
                         unfinished=100 * (~J.finished).mean(), median_new_tokens=float(J.n_new.median()))
                Pf = F.pivot(index="idx", columns="cond", values="fpred")
                gold = F.drop_duplicates("idx").set_index("idx").gold.reindex(Pf.index)
                ok = Pf.eq(gold, axis=0)
                r["acc_free_base"] = 100 * ok.baseline.mean()
                r["effects"] = {c: paired(ok, "baseline", c) for c in PERT}
                labs = {it["idx"]: it["labels"] for it in data[t] if it["set"] == "disc"}
                lp = [label_pos(s, labs[i], t) for s, i in zip(J.text, J.idx)]
                assert all((a is None and pd.isna(b)) or a == b for (a, _), b in zip(lp, J.fpred)), (m, fmt, t)
                J["sol"] = [p is not None and p >= SOL_CHARS for _, p in lp]
                r["by_cond"] = {c: dict(n=int(len(d)), agree=int((d.fpred == d.pred).sum()),
                                        none=int(d.fpred.isna().sum()), short=int((d.n_new <= 10).sum()),
                                        unfinished=int((~d.finished).sum()), sol=int(d.sol.sum()),
                                        sol_free_ok=int((d.sol & (d.fpred == d.gold)).sum()),
                                        sol_con_ok=int((d.sol & (d.pred == d.gold)).sum()))
                                for c, d in J.groupby("cond")}
                out.append(r)
    for fmt in ("bf16", "nf4"):
        for m in CORE:
            rows = [(r, c) for r in out if r["model"] == m and r["fmt"] == fmt for c in PERT]
            if rows:
                ph = holm([r["effects"][c]["p"] for r, c in rows])
                for (r, c), p in zip(rows, ph):
                    r["effects"][c]["p_holm"] = float(p)
    S["e9"] = out


def main():
    S = {}
    e7(S); e9(S)
    json.dump(S, open(os.path.join(OUTD, "pos_summary.json"), "w"), indent=1, default=float)
    for r in S["e7"]:
        print(r["model"], r["fmt"], r["task"], "gain", round(r["first_gain"]["delta"], 2),
              "p_holm", round(r["first_gain"].get("p_holm", float("nan")), 4),
              "mbody removes", None if r["mbody_share_removed"] is None else round(r["mbody_share_removed"], 2),
              "mtail removes", None if r["mtail_share_removed"] is None else round(r["mtail_share_removed"], 2),
              "sandwich", round(r["sandwich_vs_last"]["delta"], 2))
        if "ranges" in r:
            print("   ctl mid", {k: round(v["delta"], 2) for k, v in r["ctl_mid"].items()},
                  "pre", {k: round(v["delta"], 2) for k, v in r["ctl_pre"].items()},
                  "ranges", {q: (round(v["mbody"]["delta"], 2), round(v["mfill"]["delta"], 2)) for q, v in r["ranges"].items()})
    for r in S["e9"]:
        sig = [(c, round(v["delta"], 1)) for c, v in r["effects"].items() if v.get("p_holm", 1) < .05]
        print(r["model"], r["fmt"], r["task"], "agree", round(r["agree"], 1), "none", round(r["none"], 1),
              "acc_free", round(r["acc_free_base"], 1), "sig", sig,
              "solution first", {c: v["sol"] for c, v in r["by_cond"].items() if v["sol"]})


if __name__ == "__main__":
    main()
