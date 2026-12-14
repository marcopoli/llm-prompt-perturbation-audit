"""Audit of the free-form label extraction (E9) on the solution-first answers (label at character 40 or later).
For every such answer: the pattern that gave the label, and an alternative rule that takes the LAST label mention
(last "answer is L", else the last parenthesized letter, else the last standalone capital among the labels).
Prints counts, all disagreements, and a fixed random sample of 50 answers for manual reading. Read only."""
import json, os, re, sys
import numpy as np, pandas as pd

HOME = os.environ.get("V3HOME", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RES = os.path.join(HOME, "results")
sys.path.insert(0, os.path.join(HOME, "scripts"))
from an_v3_pos import PATS, WORD, SOL_CHARS, label_pos

CORE = ["llama31-8b-it", "gemma2-9b-it", "qwen25-7b-it"]
TASKS = ["mnli", "bbh_date", "arc"]
PERT = ["baseline", "lex_rewrite", "lex_typo", "lex_lowercase", "struct_inst_first", "ctx_role", "ctx_irrelevant",
        "fmt_caps", "fmt_separators", "instruction_rewrite"]
data = json.load(open(os.path.join(HOME, "items_v3.json")))["tasks"]


def which(txt, labels, task):
    for i, p in enumerate(PATS):
        for m in re.finditer(p, txt, flags=re.I if p.startswith("answer") else 0):
            if m.group(1).upper() in labels:
                return i + 1
    return 5 if task.startswith("mnli") and WORD.search(txt) else 0


def last_rule(txt, labels):
    for p, fl in ((PATS[1], re.I), (PATS[2], 0), (PATS[3], 0)):
        hits = [m.group(1).upper() for m in re.finditer(p, txt, flags=fl) if m.group(1).upper() in labels]
        if hits:
            return hits[-1]
    return None


rows = []
for m in CORE:
    for fmt in ("bf16", "nf4"):
        for t in TASKS:
            labs = {it["idx"]: it["labels"] for it in data[t] if it["set"] == "disc"}
            F = pd.DataFrame([json.loads(l) for l in open(os.path.join(RES, m, fmt, f"{t}_disc_free.jsonl"))])
            C = pd.DataFrame([json.loads(l) for l in open(os.path.join(RES, m, fmt, f"{t}_disc.jsonl"))])
            C = C[C.cond.isin(PERT)][["idx", "cond", "pred", "gold"]]
            J = F.merge(C, on=["idx", "cond", "gold"], how="inner")
            for r in J.itertuples():
                L, pos = label_pos(r.text, labs[r.idx], t)
                if L is None or pos < SOL_CHARS:
                    continue
                rows.append(dict(model=m, fmt=fmt, task=t, cond=r.cond, idx=r.idx, gold=r.gold, pred=r.pred, first=L,
                                 last=last_rule(r.text, labs[r.idx]), pat=which(r.text, labs[r.idx], t), text=r.text))
D = pd.DataFrame(rows)
print("solution-first answers", len(D), "by task", D.task.value_counts().to_dict())
print("pattern of the extracted label (1 start, 2 answer is, 3 parenthesized, 4 standalone, 5 MNLI word):", D.pat.value_counts().sort_index().to_dict())
D["agree"] = D["first"] == D["last"]
print("first vs last rule agree", int(D.agree.sum()), "of", len(D))
print("accuracy first rule", round(100 * (D["first"] == D.gold).mean(), 1), "last rule", round(100 * (D["last"] == D.gold).mean(), 1),
      "constrained", round(100 * (D.pred == D.gold).mean(), 1))
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 400)
print("\n=== disagreements (first != last)")
for r in D[~D.agree].itertuples():
    print(f"--- {r.model} {r.fmt} {r.task} {r.cond} idx={r.idx} gold={r.gold} first={r.first} last={r.last} pat={r.pat}\n{r.text[-700:]!r}")
print("\n=== random sample of 50 (seed 7)")
S = D.sample(50, random_state=7)
for r in S.itertuples():
    print(f"--- {r.model} {r.fmt} {r.task} {r.cond} idx={r.idx} gold={r.gold} first={r.first} last={r.last} pat={r.pat}\n{r.text[-420:]!r}")
D.drop(columns="text").to_csv(os.path.join(HOME, "scratch", "audit_free_solution_first.csv"), index=False)
