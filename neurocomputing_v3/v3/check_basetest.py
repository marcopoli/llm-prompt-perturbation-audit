"""Independent CPU check of the base-model smoke test (Qwen2.5-0.5B base, tag basetest): recompute the label scores of
some rows with a plain float32 forward pass over prompt + form tokens, using only the forms valid for that prompt, and
compare with the GPU output (bfloat16 model, batched, appended openers)."""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import run_v3 as R
from transformers import AutoTokenizer, AutoModelForCausalLM
HF = "Qwen/Qwen2.5-0.5B"
OD = os.path.join(R.OUT, "qwen25-0.5b-base", "bf16_basetest")
items = json.load(open(R.ITEMS))["tasks"]
tok = AutoTokenizer.from_pretrained(HF)
model = AutoModelForCausalLM.from_pretrained(HF, torch_dtype=torch.float32).eval()
sc = R.V3Scorer.__new__(R.V3Scorer); sc.tok = tok; sc.mtype = "base"; sc.mode = "std"; sc.dropped = []; sc.hf = HF
sc._variants()
worst = 0.0; agree = n = 0
for task in ("mnli", "arc"):
    rows = [json.loads(l) for l in open(os.path.join(OD, f"{task}_disc.jsonl"))]
    by = {(it["idx"]): it for it in items[task]}
    for r in [x for x in rows if x["cond"] in ("baseline", "struct_inst_first", "lex_typo", "fmt_separators")][:24]:
        it = by[r["idx"]]; user = it["prompts"][r["cond"]]
        ids = tok(user.rstrip()).input_ids
        m = sc.mask_for(user)
        ref_b, ref_p = {}, {}
        for L in it["labels"]:
            for j, (kind, s) in enumerate(sc.seqs[L]):
                if not m[L][j]:
                    continue
                x = torch.tensor([ids + list(s)])
                with torch.no_grad():
                    lp = torch.log_softmax(model(x).logits[0].float(), -1)
                v = sum(float(lp[len(ids) - 1 + k, t]) for k, t in enumerate(s))
                d = ref_b if kind == "bare" else ref_p
                d[L] = np.logaddexp(d.get(L, -np.inf), v)
        for L in it["labels"]:
            for ref, key in ((ref_b, "lp_bare"), (ref_p, "lp_paren")):
                if L in ref:
                    worst = max(worst, abs(ref[L] - r[key][L]))
        tot = {L: np.logaddexp(ref_b.get(L, -np.inf), ref_p.get(L, -np.inf)) for L in it["labels"]}
        agree += max(tot, key=tot.get) == r["pred"]; n += 1
        if n <= 3:
            print(task, r["cond"], "valid A forms:", [sc.vstr["A"][j] for j in range(len(sc.seqs["A"])) if m["A"][j]],
                  "| ref bare A %.3f gpu %.3f | ref paren A %.3f gpu %.3f" % (ref_b["A"], r["lp_bare"]["A"], ref_p["A"], r["lp_paren"]["A"]))
print(f"rows {n}: largest |ref - gpu| {worst:.3f} nats; argmax agreement {agree}/{n}")
for task in ("mnli", "arc"):
    z = np.load(os.path.join(OD, f"{task}_disc_lens.npz"))
    a = z["lens"].astype(np.float32)
    print(task, "lens", a.shape, "finite share %.3f" % np.isfinite(a[~np.isnan(a)]).mean() if np.any(~np.isnan(a)) else "all nan")
