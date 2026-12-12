"""GPU check after internal review round 8 (writes only analysis_v3/checks/r8gpu_opener*.json).
Usage: an_v3_r8gpu_opener.py [bf16|fp32]. bf16: the three core instruction models. fp32: their smaller siblings with the
same label forms (Llama 3.2-3B, Qwen 2.5-3B, Gemma 2-2B) in 32-bit arithmetic, where the rounding noise of another batch is
negligible, so that the check tests the scoring logic itself.
Scoring the two-token label continuations with appended openers (one row per prompt with a tree attention mask, as in
run_v3) against scoring each continuation as its own row of a standard left-padded batch (the prompt and the prompt
plus each opener as separate rows, same code path with no appended openers). Three core instruction models in
bfloat16; first 12 MultiNLI and ARC discovery items, all conditions given as a plain user message; batches of 24
prompts. Reported: largest and median absolute difference of the label log probability (lp_any, nats) and the agreement
of the predicted label. Waits for 40 GB of available memory before loading a model (the GPU is shared)."""
import json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_v3 as R

HOME = os.environ.get("V3HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
items = json.load(open(os.path.join(HOME, "items_v3.json")))["tasks"]
mode = sys.argv[1] if len(sys.argv) > 1 else "bf16"
KEYS = ("llama31-8b-it", "qwen25-7b-it", "gemma2-9b-it")
if mode == "fp32":
    KEYS = ("llama32-3b-it", "qwen25-3b-it", "gemma2-2b-it")
    R.quant_kwargs = lambda fmt, skip=None: ({"dtype": torch.float32}, torch.float32)
out = {}
for key in KEYS:
    # unified memory: MemAvailable counts the reclaimable page cache, which mem_get_info() reports as used
    while int(next(x for x in open("/proc/meminfo") if x.startswith("MemAvailable")).split()[1]) < 40e6:
        time.sleep(30)
    hf, mtype = R.MODELS[key]
    sc = R.V3Scorer(hf, mtype, "bf16")     # in fp32 mode, quant_kwargs above overrides the format
    assert next(sc.model.parameters()).dtype == (torch.float32 if mode == "fp32" else torch.bfloat16)
    rows, labs = [], []
    for task in ("mnli", "arc"):
        for it in [x for x in items[task] if x["set"] == "disc"][:12]:
            for c, p in it["prompts"].items():
                if isinstance(p, str):
                    rows.append(sc.render(p)); labs.append(it["labels"])
    ops = list(sc.openers)
    diffs, agree = [], []
    for s in range(0, len(rows), 24):
        rb, lb = rows[s:s + 24], labs[s:s + 24]
        G1 = sc.gather(sc.forward(rb, hidden=False)[0])
        sc.openers = []                                   # standard padded batch, no appended openers
        lp2, _ = sc.forward(list(rb) + [r + [o] for r in rb for o in ops], hidden=False)
        sc.openers = ops
        n = len(rb)
        A2 = lp2[:n, 0, sc.first_ids].cpu().numpy()
        Bs2 = [torch.stack([lp2[n + b * len(ops) + k, 0, ids] for b in range(n)]).cpu().numpy()
               for k, ids in enumerate(sc.sec_ids)]
        for b in range(n):
            s1 = sc.label_scores(G1, b, lb[b]); s2 = sc.label_scores((A2, Bs2), b, lb[b])
            diffs += [abs(s1[L][2] - s2[L][2]) for L in lb[b]]
            agree.append(max(s1, key=lambda L: s1[L][2]) == max(s2, key=lambda L: s2[L][2]))
    out[key] = dict(rows=len(rows), openers=[sc.tok.decode([o]) for o in ops], max_abs_diff=float(np.max(diffs)),
                    median_abs_diff=float(np.median(diffs)), n_labels=len(diffs), argmax_agree=float(np.mean(agree)))
    print(key, out[key], flush=True)
    del sc; torch.cuda.empty_cache()
json.dump(out, open(os.path.join(HOME, "analysis_v3", "checks", "r8gpu_opener.json" if mode == "bf16" else "r8gpu_opener_fp32.json"), "w"), indent=1)
