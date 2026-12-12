import json, sys, collections, numpy as np
from transformers import AutoTokenizer
new_dir, old_dir, hf = sys.argv[1], sys.argv[2], sys.argv[3]
tok = AutoTokenizer.from_pretrained(hf)
for task in sys.argv[4].split(","):
    new = [json.loads(l) for l in open(f"{new_dir}/{task}_disc.jsonl")]
    old = {}
    for l in open(f"{old_dir}/{task}.jsonl"):
        r = json.loads(l); old[(r["idx"], r["cond"])] = r
    agree_b = agree_a = n = 0; mass = []; paren_share = []; plain_agree = []
    for r in new:
        o = old.get((r["idx"], r["cond"]))
        if o is None: continue
        n += 1; agree_b += r["pred_bare"] == o["pred"]; agree_a += r["pred"] == o["pred"]
        mass.append(r["mass_any"])
        pb = sum(np.exp(v) for v in r["lp_bare"].values()); pp = sum(np.exp(v) for v in r["lp_paren"].values())
        paren_share.append(pp / (pb + pp))
        if "pred_plain" in r: plain_agree.append(r["pred_plain"] == r["pred"])
    print(f"{task}: n={n} new bare vs old pred {agree_b/n:.3f}; new any vs old pred {agree_a/n:.3f}; "
          f"label mass median {np.median(mass):.3f} min {np.min(mass):.3f}; paren share median {np.median(paren_share):.3f}; "
          f"baseline plain==batched {np.mean(plain_agree) if plain_agree else float('nan'):.3f} (n={len(plain_agree)})")
    r = new[0]
    print("  example:", r["cond"], r["gold"], r["pred"], r["pred_bare"], {k: r[k] for k in ("lp_bare", "lp_paren", "mass_any", "ent")},
          [tok.decode([t]) for t, _ in r["top"][:5]], "drift len", len(r.get("drift", [])), "cf", r.get("cf"))
