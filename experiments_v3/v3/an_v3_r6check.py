"""Checks after internal review round 6 (CPU only; writes only analysis_v3/checks/r6check_free_disagreements.json).
A. 
Free-form vs constrained disagreements of the core instruction models (discovery items, ten conditions), split by
where the extracted label appears: no label, label within the first 40 characters, label at character 40 or later
(solution first), with the number of new tokens of the early-label disagreements. Uses the extraction of an_v3_pos.
B. Numerical flip rate of the base-model runs with the answer cue (baseline prompts scored again outside the batch;
   label_stats of an_v3_core), discovery items."""
import json, os
import pandas as pd
from an_v3_pos import label_pos, SOL_CHARS, CORE, TASKS, PERT, RES, OUTD, HOME
from an_v3_core import load, label_stats

data = json.load(open(os.path.join(HOME, "items_v3.json")))["tasks"]
tot = dict(n=0, disagree=0, none=0, early=0, sol=0, early_short=0, sol_agree=0, sol_disagree=0)
for m in CORE:
    for fmt in ("bf16", "nf4"):
        for t in TASKS:
            F = pd.DataFrame([json.loads(l) for l in open(os.path.join(RES, m, fmt, f"{t}_disc_free.jsonl"))])
            C = pd.DataFrame([json.loads(l) for l in open(os.path.join(RES, m, fmt, f"{t}_disc.jsonl"))])
            C = C[C.cond.isin(["baseline"] + PERT)][["idx", "cond", "pred", "gold"]]
            J = F.merge(C, on=["idx", "cond", "gold"], how="inner")
            labs = {it["idx"]: it["labels"] for it in data[t] if it["set"] == "disc"}
            pos = [label_pos(s, labs[i], t)[1] for s, i in zip(J.text, J.idx)]
            J["pos"] = pos
            D = J[J.fpred != J.pred]
            tot["n"] += len(J); tot["disagree"] += len(D)
            tot["none"] += int(D.fpred.isna().sum())
            e = D[D.fpred.notna() & D.pos.notna() & (D.pos < SOL_CHARS)]
            tot["early"] += len(e); tot["early_short"] += int((e.n_new <= 10).sum())
            s = J[J.pos.notna() & (J.pos >= SOL_CHARS)]
            tot["sol"] += len(s); tot["sol_disagree"] += int((s.fpred != s.pred).sum()); tot["sol_agree"] += int((s.fpred == s.pred).sum())
tot["check_sum"] = tot["none"] + tot["early"] + tot["sol_disagree"]
print(tot)
cue = []
for m in ("llama31-8b-base", "qwen25-7b-base", "gemma2-9b-base"):
    for fmt in ("bf16", "nf4"):
        for t in TASKS:
            s = label_stats(load(m, fmt, t, "disc", tag="_cue"))
            cue.append(dict(model=m, fmt=fmt, task=t, noise_flip=s.get("noise_flip"), noise_n=s.get("noise_n")))
tot["cue_noise"] = cue
print(pd.DataFrame(cue).to_string())
json.dump(tot, open(os.path.join(OUTD, "checks", "r6check_free_disagreements.json"), "w"), indent=1)
