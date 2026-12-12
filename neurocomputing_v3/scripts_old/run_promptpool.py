"""Optimized-baseline experiment.

For each task, a pool of ten candidate instructions (candidate 0 is the original
shared baseline) is scored on the original items. Each candidate is also scored
under the seven perturbations that can be applied automatically to any instruction
(the two hand-written rewrites are specific to the original baseline and are not
used). The analysis then selects the best candidate on one half of the items and
measures the perturbation effects of that candidate on the other half.
Scoring is unchanged (run_ext.Scorer).
"""
import argparse, json, os, random, re, time
import numpy as np
import nlpaug.augmenter.char as nac
from run_ext import Scorer, load_items, compose, summarize, TASKS, OUT

LEG = "Answer with one letter only: A for entailment, B for neutral, C for contradiction."
POOL = {
    "mnli": [
        "Does the premise entail, contradict, or is it neutral to the hypothesis?\n" + LEG,
        "Read the premise and the hypothesis. Is the hypothesis entailed by the premise, contradicted by it, or neither?\n" + LEG,
        "Classify the relation between the premise and the hypothesis as entailment, neutral, or contradiction.\n" + LEG,
        "Given the premise, is the hypothesis true (entailment), possibly true (neutral), or false (contradiction)?\n" + LEG,
        "Natural language inference task. Decide whether the premise entails the hypothesis, contradicts it, or is neutral.\nReply with a single letter: A = entailment, B = neutral, C = contradiction.",
        "If the premise is true, must the hypothesis also be true (A), might it be true (B), or must it be false (C)?\nAnswer with one letter only.",
        "Options:\nA) entailment\nB) neutral\nC) contradiction\nWhich option describes the relation between the premise and the hypothesis? Answer with the letter only.",
        "What is the logical relationship between the two sentences above?\n" + LEG,
        "Does the hypothesis follow from the premise? Choose A if it follows (entailment), B if it may or may not be true (neutral), C if it is false given the premise (contradiction). Answer with the letter only.",
        "Determine the inference label for this premise-hypothesis pair.\n" + LEG,
    ],
    "bbh_date": [
        "Choose the best answer. Respond with only the letter.",
        "Select the correct date from the options. Respond with only the letter.",
        "Work out the date and pick the matching option. Answer with the letter only.",
        "Which option is the correct answer? Reply with a single letter.",
        "Answer the date question above by choosing one of the options. Output only the letter of your choice.",
        "Think about the calendar carefully and choose the correct option. Respond with only the letter.",
        "Pick the option that answers the question correctly. Give only its letter.",
        "Answer with only the letter of the correct choice.",
        "Solve the date problem and respond with the letter of the correct option only.",
        "The correct answer is one of the options above. Respond with only its letter.",
    ],
    "arc": [
        "Answer with only the letter of the correct choice.",
        "Choose the best answer. Respond with only the letter.",
        "Select the correct answer to the science question. Respond with only the letter.",
        "Which option is correct? Reply with a single letter.",
        "Answer the question above by choosing one of the options. Output only the letter of your choice.",
        "Use your science knowledge to choose the correct option. Answer with the letter only.",
        "Pick the option that answers the question correctly. Give only its letter.",
        "Read the question and the choices, then respond with the letter of the correct choice only.",
        "The correct answer is one of the choices above. Respond with only its letter.",
        "Solve this multiple-choice science question. Respond with the letter of the correct choice only.",
    ],
}
PERTS = ["lex_typo", "lex_lowercase", "struct_inst_first", "ctx_role", "ctx_irrelevant",
         "fmt_caps", "fmt_separators"]


def lower_keep_labels(s):
    low = s.lower()
    low = re.sub(r"\(([a-f])\)", lambda m: "(" + m.group(1).upper() + ")", low)
    low = re.sub(r"(?<![A-Za-z(])([a-f])(?=\)|\s*=|\s+for\b|\s+if\b)", lambda m: m.group(1).upper(), low)
    return low


def typos(instr, n, seed):
    aug = nac.RandomCharAug(action="substitute", aug_char_p=0.05)
    random.seed(seed); np.random.seed(seed)
    out = []
    for _ in range(n):
        try:
            out.append(aug.augment(instr)[0])
        except Exception:
            out.append(instr)
    return out


def variants(task, k, n):
    ins = POOL[task][k]
    ty = typos(ins, n, 42 + k)
    v = {"baseline": [ins] * n, "lex_typo": ty, "lex_lowercase": [lower_keep_labels(ins)] * n,
         "struct_inst_first": [ins] * n,
         "ctx_role": ["You are an expert linguist and logician. " + ins] * n,
         "ctx_irrelevant": ["Note: This is part of a larger evaluation suite. " + ins] * n,
         "fmt_caps": [ins.upper()] * n, "fmt_separators": [ins] * n}
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True)
    ap.add_argument("--hf", required=True)
    ap.add_argument("--type", default="instruct")
    ap.add_argument("--quant", default="nf4")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    if a.show:
        for t in TASKS:
            for k in range(len(POOL[t])):
                v = variants(t, k, 2)
                print(t, k, {c: v[c][0] for c in ("baseline", "lex_lowercase", "lex_typo")})
        return
    od = os.path.join(OUT, a.key); os.makedirs(od, exist_ok=True)
    t0 = time.time()
    sc = Scorer(a.hf, a.type, a.quant)
    for task in TASKS:
        fn = os.path.join(od, f"{task}_pool.jsonl")
        if os.path.exists(fn + ".done"):
            continue
        items = load_items(task)
        items = items[: int(os.environ.get("LIMIT", len(items)))]
        V = [variants(task, k, len(items)) for k in range(len(POOL[task]))]
        with open(fn, "w") as f:
            for j, it in enumerate(items):
                for k, v in enumerate(V):
                    for c in ["baseline"] + PERTS:
                        instr = v[c][j]
                        mode = c if c in ("struct_inst_first", "fmt_separators") else "plain"
                        prompt = compose(mode, it["body"], instr)
                        lp, _, _ = sc.score(prompt, it["labels"])
                        pred, margin = summarize(lp)
                        f.write(json.dumps({"idx": it["idx"], "cand": k, "cond": c, "gold": it["gold"],
                                            "pred": pred, "correct": pred == it["gold"],
                                            "margin": margin}) + "\n")
                if (j + 1) % 50 == 0:
                    f.flush(); print(f"  {a.key} {task} {j+1}/{len(items)} {time.time()-t0:.0f}s", flush=True)
        open(fn + ".done", "w").write("ok")
    print(f"finished pool {a.key} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
