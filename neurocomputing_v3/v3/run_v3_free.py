"""Free-form generation check (E9): greedy decoding of up to 256 new tokens from the same prompts as the
constrained scoring, for instruction-tuned models; the answer label is extracted from the text and later
compared with the constrained prediction of the core run (joined on item and condition).
Extraction: the first answer letter by the patterns of the earlier check; for MNLI, if no letter is found,
the first label word (entailment / neutral / contradiction)."""
import argparse, json, os, re, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_v3 import MODELS, ITEMS, OUT, ORIG, DATE, quant_kwargs

PATS = [r"^\s*\**\s*\(?([A-F])\)?(?=[\s\.\):,*]|$)", r"answer(?: is)?\s*[:\-]?\s*\**\s*\(?([A-F])\)?\b",
        r"\(([A-F])\)", r"\b([A-F])\b"]
WORD = re.compile(r"\b(entail\w*|neutral|contradict\w*)\b", re.I)


def extract(txt, labels, task):
    for p in PATS:
        for m in re.finditer(p, txt, flags=re.I if p.startswith("answer") else 0):
            L = m.group(1).upper()
            if L in labels:
                return L, "letter"
    if task.startswith("mnli"):
        m = WORD.search(txt)
        if m:
            w = m.group(1).lower()
            return ("A" if w.startswith("entail") else "B" if w == "neutral" else "C"), "word"
    return None, "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True); ap.add_argument("--fmt", default="bf16")
    ap.add_argument("--tasks", default="mnli,bbh_date,arc"); ap.add_argument("--sets", default="disc")
    ap.add_argument("--conds", default="orig"); ap.add_argument("--max_new", type=int, default=256)
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    hf, mtype = MODELS[a.key]
    assert mtype == "instruct"
    od = os.path.join(OUT, a.key, a.fmt); os.makedirs(od, exist_ok=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(hf); tok.padding_side = "left"
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    kw, _ = quant_kwargs(a.fmt, None)
    attn = "eager" if "gemma-2" in hf.lower() else "sdpa"
    model = AutoModelForCausalLM.from_pretrained(hf, device_map="cuda", attn_implementation=attn, **kw).eval()
    data = json.load(open(ITEMS))["tasks"]
    for task in a.tasks.split(","):
        for sset in a.sets.split(","):
            fn = os.path.join(od, f"{task}_{sset}_free.jsonl")
            if os.path.exists(fn + ".done"):
                continue
            items = [it for it in data[task] if it["set"] == sset]
            items = items[: a.limit] if a.limit else items
            conds = ORIG if a.conds == "orig" else a.conds.split(",")
            jobs = []
            for it in items:
                for c in conds:
                    ps = tok.apply_chat_template([{"role": "user", "content": it["prompts"][c]}], tokenize=False,
                                                 add_generation_prompt=True, date_string=DATE)
                    jobs.append((it, c, ps))
            jobs.sort(key=lambda x: len(x[2]))
            with open(fn, "w") as f:
                for s in range(0, len(jobs), a.batch):
                    chunk = jobs[s: s + a.batch]
                    enc = tok([x[2] for x in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                    with torch.inference_mode():
                        out = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False, pad_token_id=pad,
                                             temperature=None, top_p=None, top_k=None)
                    new = out[:, enc["input_ids"].shape[1]:]
                    eos = model.generation_config.eos_token_id
                    eos = set(eos if isinstance(eos, list) else [eos])
                    for (it, c, _), row in zip(chunk, new.tolist()):
                        n = next((i for i, t in enumerate(row) if t in eos), None)
                        txt = tok.decode(row[: n] if n is not None else row, skip_special_tokens=True)
                        lab, how = extract(txt, it["labels"], task)
                        f.write(json.dumps({"idx": it["idx"], "set": sset, "cond": c, "gold": it["gold"], "fpred": lab,
                                            "how": how, "fcorrect": lab == it["gold"], "text": txt,
                                            "n_new": n if n is not None else len(row), "finished": n is not None}) + "\n")
                    f.flush()
                    print(f"  {a.key}/{a.fmt} {task}/{sset} {min(s + a.batch, len(jobs))}/{len(jobs)} "
                          f"{time.time()-t0:.0f}s", flush=True)
            if not a.limit:
                open(fn + ".done", "w").write("ok")
    print(f"finished free {a.key}/{a.fmt} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
