"""Robustness of instruction-level semantic distance to the choice of sentence encoder.
Recomputes d_sem with three encoders and repeats the cell- and item-level analyses."""
import json, sys, numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score
from sentence_transformers import SentenceTransformer
from pathlib import Path
BASE = Path(__file__).resolve().parents[1]
C = str(BASE.parent / "hcnlp_experiment_data" / "perturbation_cache")
A = str(BASE / "outputs")
TASKS = {"mnli": "mnli_cache.json", "bbh_date": "bbh_cache.json", "arc": "arc_cache.json"}
PERTS = ["lex_rewrite", "lex_typo", "lex_lowercase", "struct_inst_first", "ctx_role",
         "ctx_irrelevant", "fmt_caps", "fmt_separators", "instruction_rewrite"]
ENC = {"minilm": "sentence-transformers/all-MiniLM-L6-v2",
       "mpnet": "sentence-transformers/all-mpnet-base-v2",
       "bge-m3": "BAAI/bge-m3"}
NTYPO = 30
caches = {t: json.load(open(f"{C}/{f}"))["entries"] for t, f in TASKS.items()}
rows = []
for name, hf in ENC.items():
    m = SentenceTransformer(hf, device="cpu")
    def d(a, b):
        e = m.encode([a] + b, normalize_embeddings=True)
        return float(np.mean(1 - e[1:] @ e[0]))
    for t, ce in caches.items():
        base = ce["0"]["baseline"]["instruction"]
        for p in PERTS:
            if p == "lex_typo":
                pert = [ce[str(i)]["lex_typo"]["instruction"] for i in range(NTYPO)]
            else:
                pert = [ce["0"][p]["instruction"]]
            v = 0.0 if pert == [base] else d(base, pert)
            rows.append(dict(encoder=name, task=t, pert=p, d_sem=round(v, 4)))
D = pd.DataFrame(rows)
D.to_csv(f"{A}/dsem_encoders.csv", index=False)
cells = pd.read_csv(f"{A}/orig_cells_reanalysis.csv")
cells = cells[cells.instruct].drop(columns=["d_sem"])
items = pd.read_csv(f"{A}/orig_margin_items.csv")
items = items[items.model.isin(cells.model.unique())]
assert len(items) == 22950
out = {}
for name in ENC:
    dd = D[D.encoder == name][["task", "pert", "d_sem"]]
    c = cells.merge(dd, on=["task", "pert"])
    it = items.merge(dd, on=["task", "pert"])
    out[name] = dict(
        n_cells=len(c),
        r_absdacc=round(pearsonr(c.d_sem, c.dacc.abs())[0], 3),
        r_fr=round(pearsonr(c.d_sem, c.fr)[0], 3),
        rho_fr=round(spearmanr(c.d_sem, c.fr)[0], 3),
        auc_item=round(roc_auc_score(it.flip, it.d_sem), 3),
        n_zero=int((c.d_sem == 0).sum()),
        fr_zero=round(c[c.d_sem == 0].fr.mean(), 3), fr_pos=round(c[c.d_sem > 0].fr.mean(), 3))
print(D.pivot_table(index=["task", "pert"], columns="encoder", values="d_sem").to_string())
print(json.dumps(out, indent=1))
json.dump(out, open(f"{A}/dsem_encoders_summary.json", "w"), indent=1)
