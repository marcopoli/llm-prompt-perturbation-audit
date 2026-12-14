"""Format-change AUROC (bf16 margin -> NF4 answer differs): pooled raw margins vs margins ranked within each model.
Same items and rule as format_flip_auc of an_v3_extra. Read only."""
import json, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
RES = os.path.join(os.environ.get("V3HOME", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "results")
CORE = ["llama31-8b-it", "qwen25-7b-it", "gemma2-9b-it"]
def load(m, f, t, s):
    fn = os.path.join(RES, m, f, f"{t}_{s}.jsonl")
    if not os.path.exists(fn + ".done"):
        return None
    d = pd.DataFrame([json.loads(l) for l in open(fn)])
    return d[d.cond == "baseline"].set_index("idx")
for t in ("mnli", "bbh_date", "arc"):
    rows = []
    for m in CORE:
        for s in ("disc", "rep"):
            a, b = load(m, "bf16", t, s), load(m, "nf4", t, s)
            if a is None or b is None:
                continue
            j = a[["pred", "margin"]].join(b[["pred"]], rsuffix="_nf4", how="inner")
            rows += [(m, s, i, float(r.pred != r.pred_nf4), -float(r.margin)) for i, r in j.iterrows()]
    F = pd.DataFrame(rows, columns=["model", "set", "idx", "y", "s"])
    F["r"] = F.groupby("model").s.rank(pct=True)
    # stratified AUROC: only pairs of a changed and an unchanged answer of the same model
    num = den = 0.0
    for m, x in F.groupby("model"):
        npos, nneg = int(x.y.sum()), int((1 - x.y).sum())
        num += roc_auc_score(x.y, x.s) * npos * nneg; den += npos * nneg
    print(t, "n", len(F), "changed", int(F.y.sum()), "pooled raw", round(roc_auc_score(F.y, F.s), 4),
          "pooled within-model ranks", round(roc_auc_score(F.y, F.r), 4), "within-model pairs only", round(num / den, 4),
          "median bf16 margin by model", (-F.groupby("model").s.median()).round(2).to_dict())
