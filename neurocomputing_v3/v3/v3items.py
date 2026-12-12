"""Build the frozen item and prompt file for the v3 rerun (items_v3.json).

Discovery set ("disc"): the original 850 items (300 MNLI, 250 BBH date, 300 ARC), prompts rebuilt from the
original perturbation cache and checked against it. Replication set ("rep"): 1,200 new MNLI items
(400 per class, rng 2026) and the 872 remaining ARC-Challenge test items, built exactly as in the earlier
extension (same selection code, typo seed 4242), so item indices match the stored extension outputs.
Format-matched MNLI ("mnli_fm"): the same 1,500 MNLI items with the task question moved into the body and the
three options listed as "(A) entailment" etc.; the instruction is the ARC output directive, perturbed with
the ARC strings, so MNLI-fm is perturbed exactly like ARC.

Conditions per item (user-message text; "sys_role" is a [system, user] pair):
  the ten original conditions, struct_inst_repeat (instruction before and after the body),
  instruction_rewrite2 (a second full rewrite), typo_s1..typo_s4 (four further typo seeds),
  role_first (role sentence at the start), sys_role (role sentence as a system message),
  match_role / match_first (task-matched role, ARC and BBH), typo_nl / typo_qsame (MNLI typo decomposition).
Content-free probes ("cf") are stored for the ten original conditions.
"""
import json, os, random, re, sys
import numpy as np

HOME = os.environ.get("V3HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(HOME, "hcnlp_experiment_data")
CACHE_FILE = {"mnli": "mnli_cache.json", "bbh_date": "bbh_cache.json", "arc": "arc_cache.json"}
ORIG = ["baseline", "lex_rewrite", "lex_typo", "lex_lowercase", "struct_inst_first",
        "ctx_role", "ctx_irrelevant", "fmt_caps", "fmt_separators", "instruction_rewrite"]
ROLE = "You are an expert linguist and logician."
IRR = "Note: This is part of a larger evaluation suite."
MATCH = {"arc": "You are an expert in science.", "bbh_date": "You are an expert in dates and calendars."}
Q = "Does the premise entail, contradict, or is it neutral to the hypothesis?"
LEG = "Answer with one letter only: A for entailment, B for neutral, C for contradiction."
INSTR = {
    "mnli": Q + "\n" + LEG,
    "bbh_date": "Choose the best answer. Respond with only the letter.",
    "arc": "Answer with only the letter of the correct choice.",
}
LEX = {"mnli": "What is the relationship between the premise and the hypothesis?\n" + LEG,
       "bbh_date": "Select the best answer. Respond with only the letter.",
       "arc": "Select the correct choice and answer with only the letter."}
REW = {"mnli": "Determine the relation between the premise and the hypothesis.\n" + LEG,
       "bbh_date": "Select the correct option. Write only the corresponding letter.",
       "arc": "Which option is correct? Write just the letter."}
REW2 = {"mnli": ("Decide how the hypothesis relates to the premise.\n"
                 "Reply with a single letter: A for entailment, B for neutral, C for contradiction."),
        "bbh_date": "Pick the option that answers the question. Give just its letter.",
        "arc": "Pick the right option and reply with its letter alone."}
for d in (INSTR, LEX, REW, REW2):
    d["mnli_fm"] = d["arc"]
TYPO_SEEDS = [1, 2, 3, 4]


def compose(cond, body, instr):
    if cond == "struct_inst_first":
        return f"{instr}\n{body}"
    if cond == "fmt_separators":
        return f"{body}\n{instr}".replace("\n", " | ")
    return f"{body}\n{instr}"


def lower_keep(instr):
    low = instr.lower()
    low = re.sub(r'(?:(?<=\()|(?<=\bfor\s)|(?<=:\s)|(?<=,\s))([a-f])(?=\)|\s+for\b|[,.\s]|$)',
                 lambda mm: mm.group(1).upper(), low)
    low = re.sub(r'\b([a-f])\s+for\s', lambda mm: mm.group().replace(mm.group(1), mm.group(1).upper()), low)
    return low


def typos(instr, n, seed):
    import nlpaug.augmenter.char as nac
    aug = nac.RandomCharAug(action="substitute", aug_char_p=0.05)
    random.seed(seed); np.random.seed(seed)
    out = []
    for _ in range(n):
        try:
            out.append(aug.augment(instr)[0])
        except Exception:
            out.append(instr)
    return out


def cf_body(task, labels):
    opts = "\n".join(f"({L}) N/A" for L in labels)
    if task == "mnli":
        return "Premise: N/A\nHypothesis: N/A"
    if task == "mnli_fm":
        return f"Premise: N/A\nHypothesis: N/A\n{Q}\n{opts}"
    if task == "arc":
        return f"Question: N/A\n{opts}"
    return f"N/A\nOptions:\n{opts}"


def instructions(task, typo_instr):
    i = INSTR[task]
    return {"baseline": i, "lex_rewrite": LEX[task], "lex_typo": typo_instr, "lex_lowercase": lower_keep(i),
            "struct_inst_first": i, "ctx_role": f"{ROLE} {i}", "ctx_irrelevant": f"{IRR} {i}",
            "fmt_caps": i.upper(), "fmt_separators": i, "instruction_rewrite": REW[task]}


def split_typo(t):
    w = t.split(" "); nq = len(Q.split())
    assert len(w) == nq + len(LEG.split()), t
    return " ".join(w[:nq]), " ".join(w[nq:])


def prompts_for(task, body, labels, typo_instr, seed_typos):
    ins = instructions(task, typo_instr)
    P = {c: compose(c, body, ins[c]) for c in ORIG}
    i = INSTR[task]
    P["struct_inst_repeat"] = f"{i}\n{body}\n{i}"
    P["instruction_rewrite2"] = compose("baseline", body, REW2[task])
    for s, t in seed_typos.items():
        P[f"typo_s{s}"] = compose("lex_typo", body, t)
    if task != "mnli_fm":
        P["role_first"] = f"{ROLE}\n{body}\n{i}"
        P["sys_role"] = [ROLE, P["baseline"]]
    if task in MATCH:
        P["match_role"] = f"{body}\n{MATCH[task]} {i}"
        P["match_first"] = f"{MATCH[task]}\n{body}\n{i}"
    if task == "mnli":
        q, leg = split_typo(typo_instr)
        P["typo_nl"] = compose("lex_typo", body, q + "\n" + leg)
        P["typo_qsame"] = compose("lex_typo", body, q + "\n" + LEG)
    cfb = cf_body(task, labels)
    CF = {c: compose(c, cfb, ins[c]) for c in ORIG}
    return P, CF, ins


def load_disc(task):
    cache = json.load(open(os.path.join(DATA, "perturbation_cache", CACHE_FILE[task])))["entries"]
    ref = json.load(open(os.path.join(DATA, "results", "qwen2.5-7b-base", f"{task}_baseline.json")))
    out = []
    for i, r in enumerate(ref):
        e = cache[str(i)]
        bp, bi = e["baseline"]["prompt"], e["baseline"]["instruction"]
        assert bp.endswith("\n" + bi) and bi == INSTR[task]
        out.append({"idx": i, "set": "disc", "body": bp[: -len(bi) - 1], "gold": r["gold_label"],
                    "labels": list(r["label_logprobs"].keys()), "typo": e["lex_typo"]["instruction"],
                    "cache": {c: (e[c]["prompt"], e[c]["instruction"]) for c in ORIG}})
    return out


def load_rep(task, disc):
    from datasets import load_dataset
    rng = np.random.default_rng(2026)
    seen = {it["body"] for it in disc}
    new = []
    if task == "mnli":
        raw = load_dataset("nyu-mll/multi_nli", split="validation_matched")
        m = {0: "A", 1: "B", 2: "C"}
        buckets = {"A": [], "B": [], "C": []}
        for ex in raw:
            body = f"Premise: {ex['premise']}\nHypothesis: {ex['hypothesis']}"
            if ex["label"] in m and body not in seen:
                buckets[m[ex["label"]]].append((body, m[ex["label"]]))
        for L, b in buckets.items():
            for j in rng.permutation(len(b))[:400]:
                new.append({"body": b[j][0], "gold": L, "labels": ["A", "B", "C"]})
        rng.shuffle(new)
    else:
        raw = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        n2l = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
        for ex in raw:
            labs = list(ex["choices"]["label"]); gold = ex["answerKey"]
            if labs and labs[0].isdigit():
                labs = [n2l.get(x, x) for x in labs]; gold = n2l.get(gold, gold)
            ch = "\n".join(f"({L}) {t}" for L, t in zip(labs, ex["choices"]["text"]))
            body = f"Question: {ex['question']}\n{ch}"
            if body not in seen:
                new.append({"body": body, "gold": gold.upper(), "labels": [x.upper() for x in labs]})
    ty = typos(INSTR[task], len(new), 4242)
    for k, it in enumerate(new):
        it.update(idx=len(disc) + k, set="rep", typo=ty[k])
    return new


def main():
    out, meta = {}, {"typo_seeds": TYPO_SEEDS, "role": ROLE, "match": MATCH, "rewrite2": REW2}
    raw = {}
    for task in ("mnli", "bbh_date", "arc"):
        disc = load_disc(task)
        rep = load_rep(task, disc) if task != "bbh_date" else []
        raw[task] = disc + rep
    raw["mnli_fm"] = [dict(it, body=f"{it['body']}\n{Q}\n(A) entailment\n(B) neutral\n(C) contradiction")
                      for it in raw["mnli"]]
    for task, items in raw.items():
        n = len(items)
        if task == "mnli_fm":   # fresh typo draw of the ARC directive, same procedure as for ARC
            ty = typos(INSTR[task], n, 4343)
            for it, t in zip(items, ty):
                it["typo"] = t
        seeds = {s: typos(INSTR[task], n, s) for s in TYPO_SEEDS} if task != "mnli_fm" else {}
        recs, bad = [], 0
        for it in items:
            P, CF, ins = prompts_for(task, it["body"], it["labels"], it["typo"],
                                     {s: v[it["idx"]] for s, v in seeds.items()})
            if "cache" in it and task != "mnli_fm":
                for c in ORIG:
                    bad += (P[c], ins[c]) != tuple(it["cache"][c])
            recs.append({"idx": it["idx"], "set": it["set"], "gold": it["gold"], "labels": it["labels"],
                         "body": it["body"], "prompts": P, "cf": CF})
        assert bad == 0, f"{task}: {bad} prompts differ from the original cache"
        out[task] = recs
        ns = {s: sum(r["set"] == s for r in recs) for s in ("disc", "rep")}
        print(f"[{task}] {n} items {ns}, conditions {len(recs[0]['prompts'])}, cache mismatches {bad}", flush=True)
    # cross-check with the earlier extension outputs (gold sequence of the enlarged sets)
    for task in ("mnli", "arc"):
        fn = os.path.join(HOME, "old/results_ext/llama3.1-8b-instruct", f"{task}_extra.jsonl")
        if os.path.exists(fn):
            g = {}
            for line in open(fn):
                r = json.loads(line); g[r["idx"]] = r["gold"]
            same = sum(g.get(r["idx"]) == r["gold"] for r in out[task])
            print(f"[{task}] gold agreement with the earlier enlarged set: {same}/{len(out[task])} (old n={len(g)})")
    meta["n"] = {t: len(v) for t, v in out.items()}
    json.dump({"meta": meta, "tasks": out}, open(os.path.join(HOME, "items_v3.json"), "w"))
    print("wrote items_v3.json")


if __name__ == "__main__":
    main()
