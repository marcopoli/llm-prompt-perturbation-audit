"""Instruction-pool prompts (E8) for the v3 rerun: for each task, ten candidate instructions (candidate 0 is the
original baseline) on the discovery items, each under the baseline and the seven perturbations that apply
automatically to any instruction. Strings and procedures as in the earlier pool experiment (run_promptpool.py)."""
import json, os, sys
sys.path.insert(0, os.path.join(os.environ.get("V3HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "scripts_old"))
from run_promptpool import POOL, PERTS, variants        # same pool, typo seeds 42+k, lowercase rule
HOME = os.environ.get("V3HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
items = json.load(open(os.path.join(HOME, "items_v3.json")))["tasks"]


def compose(cond, body, instr):
    if cond == "struct_inst_first":
        return f"{instr}\n{body}"
    if cond == "fmt_separators":
        return f"{body}\n{instr}".replace("\n", " | ")
    return f"{body}\n{instr}"


out = {}
for task in ("mnli", "bbh_date", "arc"):
    its = [it for it in items[task] if it["set"] == "disc"]
    n = len(its)
    V = [variants(task, k, n) for k in range(len(POOL[task]))]
    recs = []
    for j, it in enumerate(its):
        P = {}
        for k, v in enumerate(V):
            for c in ["baseline"] + PERTS:
                P[f"p{k}_{c}"] = compose(c, it["body"], v[c][j])
        assert P["p0_baseline"] == it["prompts"]["baseline"]
        recs.append({"idx": it["idx"], "set": "disc", "gold": it["gold"], "labels": it["labels"], "body": it["body"],
                     "prompts": P, "cf": {}})
    same_typo = sum(recs[j]["prompts"]["p0_lex_typo"] == its[j]["prompts"]["lex_typo"] for j in range(n))
    print(f"[{task}] {n} items x {len(recs[0]['prompts'])} prompts; candidate-0 typo equal to the main lex_typo: {same_typo}/{n}")
    out[task] = recs
json.dump({"meta": {"pool": POOL, "perts": PERTS}, "tasks": out}, open(os.path.join(HOME, "items_pool_v3.json"), "w"))
print("wrote items_pool_v3.json")
