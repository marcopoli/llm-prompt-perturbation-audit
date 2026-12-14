"""Boundary check for base-model scoring: for every distinct 40-character prompt ending of the frozen prompt file
(with and without the answer cue), the label forms 'L', ' L', '(L', ' (L' must tokenize the same way when appended
to the prompt as on their own (no token merge across the boundary). Tokenizers only, CPU."""
import json, collections, os
from transformers import AutoTokenizer
H = os.environ.get("V3HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
items = json.load(open(os.path.join(H, "items_v3.json")))["tasks"]
ends = set()
for t in ("mnli", "bbh_date", "arc", "mnli_fm"):
    for it in items[t]:
        for c, p in it["prompts"].items():
            if isinstance(p, str):
                ends.add(p[-40:]); ends.add((p + "\nAnswer:")[-40:])
print("distinct 40-char endings (incl. cue):", len(ends))
for hf in ("unsloth/Meta-Llama-3.1-8B", "Qwen/Qwen2.5-7B", "google/gemma-2-9b"):
    tok = AutoTokenizer.from_pretrained(hf)
    forms = {v: tok(v, add_special_tokens=False).input_ids for L in "ABCDEF" for v in (L, " " + L, "(" + L, " (" + L)}
    bad = collections.Counter()
    for e in ends:
        base = tok(e, add_special_tokens=False).input_ids
        for v, s in forms.items():
            if tok(e + v, add_special_tokens=False).input_ids != base + s:
                bad[repr(v[:-1] + "L")] += 1
    print(hf, "| tokens for A forms:", [len(forms[v]) for v in ("A", " A", "(A", " (A")],
          "| boundary merges:", dict(bad) if bad else "none")
