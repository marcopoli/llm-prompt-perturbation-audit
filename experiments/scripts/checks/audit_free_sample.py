"""Print the full text of the 50 sampled solution-first answers (same sample as audit_free.py) for reading."""
import json, os, sys
import pandas as pd
HOME = os.environ.get("V3HOME", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); RES = os.path.join(HOME, "results")
D = pd.read_csv(os.path.join(HOME, "scratch", "audit_free_solution_first.csv"))
S = D.sample(50, random_state=7)
T = {}
for (m, f, t), g in S.groupby(["model", "fmt", "task"]):
    F = pd.DataFrame([json.loads(l) for l in open(os.path.join(RES, m, f, f"{t}_disc_free.jsonl"))]).set_index(["idx", "cond"])
    for r in g.itertuples():
        T[r.Index] = F.loc[(r.idx, r.cond)].text
part = int(sys.argv[1])
for i, r in enumerate(S.itertuples()):
    if i // 25 == part:
        print(f"### {i+1} {r.model} {r.fmt} {r.task} {r.cond} idx={r.idx} gold={r.gold} extracted={r.first} pat={r.pat}\n{T[r.Index]}\n")
