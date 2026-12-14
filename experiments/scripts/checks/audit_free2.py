"""Sensitivity of the free-form results (E9) to two weak points of the label extraction:
(1) "answer is L" is matched case-insensitively, so "the answer is a ..." can give A;
(2) the standalone-letter pattern can take a sentence-initial article "A" ("A month ago ...") as label A.
The strict variant requires an upper-case letter after "answer (is)" and skips a sentence-initial "A" followed by a
lower-case word. Everything else as run_v3_free.extract. Recomputes the E9 effects with both extractions, Holm over
the 27 tests of a model and format and over the 81 tests of a format, and compares. Read only."""
import json, os, re, sys
import numpy as np, pandas as pd

HOME = os.environ.get("V3HOME", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RES = os.path.join(HOME, "results")
sys.path.insert(0, os.path.join(HOME, "scripts"))
from an_v3_pos import PATS, WORD, SOL_CHARS, label_pos, paired
from an_v3_core import holm

CORE = ["llama31-8b-it", "gemma2-9b-it", "qwen25-7b-it"]
TASKS = ["mnli", "bbh_date", "arc"]
PERT = ["lex_rewrite", "lex_typo", "lex_lowercase", "struct_inst_first", "ctx_role", "ctx_irrelevant", "fmt_caps",
        "fmt_separators", "instruction_rewrite"]
P2S = re.compile(r"(?i:answer(?: is)?)\s*[:\-]?\s*\**\s*\(?([A-F])\)?\b")
data = json.load(open(os.path.join(HOME, "items_v3.json")))["tasks"]


def article(txt, m):
    """Sentence-initial 'A' followed by a lower-case word."""
    if m.group(1) != "A" or not re.match(r" [a-z]", txt[m.end(1):m.end(1) + 2]):
        return False
    pre = txt[:m.start(1)]
    return pre.strip() == "" or re.search(r"([.!?:]\s+|\n\s*)$", pre) is not None


def strict(txt, labels, task):
    for i, p in enumerate(PATS):
        it = P2S.finditer(txt) if i == 1 else re.finditer(p, txt)
        for m in it:
            if i == 3 and article(txt, m):
                continue
            L = m.group(1).upper()
            if L in labels:
                return L
    if task.startswith("mnli"):
        m = WORD.search(txt)
        if m:
            w = m.group(1).lower()
            return "A" if w.startswith("entail") else "B" if w == "neutral" else "C"
    return None


rows, eff, sol, n_all = [], [], [], 0
for m in CORE:
    for fmt in ("bf16", "nf4"):
        for t in TASKS:
            labs = {it["idx"]: it["labels"] for it in data[t] if it["set"] == "disc"}
            F = pd.DataFrame([json.loads(l) for l in open(os.path.join(RES, m, fmt, f"{t}_disc_free.jsonl"))])
            F["spred"] = [strict(s, labs[i], t) for s, i in zip(F.text, F.idx)]
            F["pos"] = [label_pos(s, labs[i], t)[1] for s, i in zip(F.text, F.idx)]
            n_all += len(F)
            same = (F.fpred.fillna("-") == F.spred.fillna("-"))
            for r in F[~same].itertuples():
                rows.append((m, fmt, t, r.cond, r.idx, r.gold, r.fpred, r.spred))
            sf = F[F.pos.notna() & (F.pos >= SOL_CHARS)]
            sol.append(dict(n=len(sf), ok_orig=int((sf.fpred == sf.gold).sum()), ok_strict=int((sf.spred == sf.gold).sum())))
            gold = F.drop_duplicates("idx").set_index("idx").gold
            for col in ("fpred", "spred"):
                Pf = F.pivot(index="idx", columns="cond", values=col)
                ok = Pf.eq(gold.reindex(Pf.index), axis=0)
                for c in PERT:
                    x = paired(ok, "baseline", c)
                    eff.append(dict(model=m, fmt=fmt, task=t, cond=c, ext=col, delta=x["delta"], p=x["p"],
                                    acc_base=100 * ok.baseline.mean()))
print("labels changed by the strict extraction:", len(rows), "of", n_all, "answers")
for r in rows:
    print("  changed:", r)
S = pd.DataFrame(sol).sum()
print("solution-first answers", S.n, "accuracy original", round(100 * S.ok_orig / S.n, 1), "strict", round(100 * S.ok_strict / S.n, 1))
E = pd.DataFrame(eff)
for (col, m, f), g in E.groupby(["ext", "model", "fmt"]):
    E.loc[g.index, "p27"] = holm(g.p.values)
for (col, f), g in E.groupby(["ext", "fmt"]):
    E.loc[g.index, "p81"] = holm(g.p.values)
W = E.pivot_table(index=["model", "fmt", "task", "cond"], columns="ext", values=["delta", "p27", "p81", "acc_base"])
d = W[("delta", "fpred")] - W[("delta", "spred")]
print("effects with a different delta:", int((d.abs() > 1e-9).sum()), "max |diff| pp", round(float(d.abs().max()), 2))
print(W[d.abs() > 1e-9].round(4).to_string())
for fam in ("p27", "p81"):
    a, b = W[(fam, "fpred")] < .05, W[(fam, "spred")] < .05
    print(fam, "significant original", int(a.sum()), "strict", int(b.sum()), "same set", bool((a == b).all()))
k = ("gemma2-9b-it", "nf4", "bbh_date", "instruction_rewrite")
print("Gemma NF4 BBH rewrite:", W.loc[k].round(4).to_dict())
