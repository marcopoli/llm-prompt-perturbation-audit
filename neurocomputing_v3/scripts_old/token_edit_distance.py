"""Model-specific token edit distance between the baseline and perturbed prompts (review round 10).
For each instruction-tuned model of the main study, every cached prompt (user message, without chat template)
is tokenized with the model's own tokenizer, and the Levenshtein distance between the token-id sequences of the
baseline and perturbed prompt is divided by the longer length. Unlike d_sem, this item-level measure sees case
changes, separators, and reordering. Tokenizers only, no GPU. Writes results_ext/token_edit_distance.csv."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from transformers import AutoTokenizer

from run_ext import DATA, OUT
CACHE = Path(DATA) / "perturbation_cache"
TASKS = {"mnli": "mnli_cache.json", "bbh_date": "bbh_cache.json", "arc": "arc_cache.json"}
PERTS = ["lex_rewrite", "lex_typo", "lex_lowercase", "struct_inst_first", "ctx_role", "ctx_irrelevant",
         "fmt_caps", "fmt_separators", "instruction_rewrite"]
TOK = {"llama3.1-8b-instruct": "unsloth/Meta-Llama-3.1-8B-Instruct", "gemma2-9b-it": "google/gemma-2-9b-it",
       "qwen2.5-7b-instruct": "Qwen/Qwen2.5-7B-Instruct"}


def lev(a, b):
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    a, b = a[i:], b[i:]
    j = 0
    while j < min(len(a), len(b)) and a[-1 - j] == b[-1 - j]:
        j += 1
    if j:
        a, b = a[:-j], b[:-j]
    if not a or not b:
        return max(len(a), len(b))
    b = np.asarray(b); prev = np.arange(len(b) + 1)
    for x in a:
        cur = np.empty_like(prev); cur[0] = prev[0] + 1
        sub = prev[:-1] + (b != x)
        dele = prev[1:] + 1
        best = np.minimum(sub, dele)
        for k in range(len(b)):  # insertion depends on cur[k]
            cur[k + 1] = min(best[k], cur[k] + 1)
        prev = cur
    return int(prev[-1])


rows = []
for m, hf in TOK.items():
    tok = AutoTokenizer.from_pretrained(hf)
    for t, f in TASKS.items():
        ce = json.load(open(CACHE / f))["entries"]
        for i in range(len(ce)):
            e = ce[str(i)]
            b = tok(e["baseline"]["prompt"], add_special_tokens=False)["input_ids"]
            for p in PERTS:
                q = tok(e[p]["prompt"], add_special_tokens=False)["input_ids"]
                rows.append(dict(model=m, task=t, pert=p, idx=i, tok_dist=lev(b, q) / max(len(b), len(q))))
    print("done", m, flush=True)
pd.DataFrame(rows).to_csv(Path(OUT) / "token_edit_distance.csv", index=False)
