"""Checks after internal review round 9 (CPU only; writes analysis_v3/checks/r9check.json and r9check_auroc_cells.csv).
A  mean absolute effect per task on the discovery items only (similar numbers of items: 300, 250, 300), next to the pooled
   values, and the root mean square effect with the sampling variance of every effect removed.
B  flip AUROC within single models and tasks for every predictor: margin, d_sem with three encoders, token edit distance,
   and the ceiling of a score with one value per edit (edits ranked by their observed flip rate in the same cell).
C  black-box proxy from the nine other pool instructions (without the shared one), with the unstratified item bootstrap of
   the main AUROC analysis; the margin on the same pairs; flip rates where all nine agree.
D  severity of the typo edit: changed words, eligible words (four or more characters), all words, and changed characters.
"""
import json, os, re, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from an_v3_core import load, PERT, RES, OUTD
from an_v3_extra import auc_ci, KEYMAP, OLD
from an_v3_rel import TASKS, POOL_PERTS
from an_v3_r5check import pool_frames
HOME = os.environ.get("V3HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHK = os.path.join(OUTD, "checks")
CORE = ["llama31-8b-it", "qwen25-7b-it", "gemma2-9b-it"]


def part_a():
    rows = []
    for m in CORE:
        for fmt in ("bf16", "nf4"):
            for t in TASKS + ["mnli_fm"]:
                fr = {s: load(m, fmt, t, s) for s in ("disc", "rep")}
                for name, sets in (("disc", ["disc"]), ("pooled", ["disc", "rep"])):
                    D = []
                    for s in sets:
                        if fr[s] is not None:
                            x = fr[s]; x = x[x.cond.isin(["baseline"] + PERT)].copy(); x["idx"] = s + "|" + x.idx.astype(str); D.append(x)
                    if not D or (name == "pooled" and len(D) < 2):
                        continue
                    d = pd.concat(D); P = d.pivot(index="idx", columns="cond", values="pred")
                    ok = P.eq(d.drop_duplicates("idx").set_index("idx").gold.reindex(P.index), axis=0).astype(int); n = len(ok)
                    dl, v = [], []
                    for c in PERT:
                        q = (ok[c] - ok.baseline).values; dl.append(100 * q.mean()); v.append(1e4 * q.var(ddof=1) / n)
                    dl, v = np.array(dl), np.array(v)
                    rows.append(dict(model=m, fmt=fmt, task=t, items=name, n=n, mean_abs=np.abs(dl).mean(),
                                     rms=np.sqrt((dl ** 2).mean()), rms_corrected=np.sqrt(max(0.0, (dl ** 2 - v).mean()))))
    R = pd.DataFrame(rows); print(R.round(2).to_string())
    g = R.groupby(["items", "task"])[["n", "mean_abs", "rms", "rms_corrected"]].agg(["min", "max"]).round(2); print(g.to_string())
    return R.to_dict("records")


def part_b():
    D = pd.read_csv(os.path.join(OLD, "dsem_encoders.csv")); T = pd.read_csv(os.path.join(OLD, "token_edit_distance.csv"))
    T["model"] = T.model.map({v: k for k, v in KEYMAP.items()}); T = T.rename(columns={"pert": "cond"})
    encs = list(D.encoder.unique()); rows = []
    for fmt in ("bf16", "nf4"):
        for m in CORE:
            for t in TASKS:
                d = load(m, fmt, t, "disc"); b0 = d[d.cond == "baseline"].set_index("idx"); X = []
                for c in PERT:
                    x = d[d.cond == c].set_index("idx").reindex(b0.index)
                    X.append(pd.DataFrame(dict(idx=b0.index, cond=c, flip=(x.pred != b0.pred).astype(int).values, margin=b0.margin.values)))
                X = pd.concat(X, ignore_index=True)
                r = dict(model=m, fmt=fmt, task=t, flips=int(X.flip.sum()), n=len(X), margin=roc_auc_score(X.flip, -X.margin))
                for e in encs:
                    s = X.cond.map(D[(D.encoder == e) & (D.task == t)].set_index("pert").d_sem)
                    assert s.notna().all(); r[f"dsem_{e}"] = roc_auc_score(X.flip, s)
                y = X.merge(T[(T.model == m) & (T.task == t)][["cond", "idx", "tok_dist"]], on=["cond", "idx"], how="left", validate="one_to_one")
                assert y.tok_dist.notna().all(); r["tok_dist"] = roc_auc_score(y.flip, y.tok_dist)
                r["ceiling_edit"] = roc_auc_score(X.flip, X.groupby("cond").flip.transform("mean")); rows.append(r)
    R = pd.DataFrame(rows); R.to_csv(os.path.join(CHK, "r9check_auroc_cells.csv"), index=False); print(R.round(3).to_string())
    num = [c for c in R.columns if c not in ("model", "fmt", "task")]
    print(R[num].agg(["min", "median", "max"]).round(4).to_string())
    print("margin above ceiling in", int((R.margin > R.ceiling_edit).sum()), "of", len(R))
    return R.to_dict("records")


def part_c():
    out = {}
    for fmt in ("bf16", "nf4"):
        X = []
        for m in CORE:
            for t in TASKS:
                P, Mg, _ = pool_frames(fmt, m, t)
                a = {k: P[[f"p{j}_baseline" for j in js]].apply(lambda r: r.value_counts().iloc[0] / len(js), axis=1).values
                     for k, js in (("a9", range(1, 10)), ("a10", range(10)))}
                for c in POOL_PERTS:
                    X.append(pd.DataFrame(dict(model=m, task=t, idx=P.index.astype(str), flip=(P[f"p0_{c}"] != P["p0_baseline"]).astype(int).values,
                                               neg9=-a["a9"], neg10=-a["a10"], negm=-Mg["p0_baseline"].values)))
        X = pd.concat(X, ignore_index=True); cl = X.task + "|" + X.idx; r = {}
        for k in ("neg9", "neg10", "negm"):
            r[f"pooled_{k}"] = auc_ci(X.flip, X[k], cl)
            for t in TASKS:
                x = X[X.task == t]; r[f"{t}_{k}"] = roc_auc_score(x.flip, x[k])
            r[f"cells_{k}"] = {f"{m}|{t}": roc_auc_score(x.flip, x[k]) for (m, t), x in X.groupby(["model", "task"])}
        for k in ("neg9", "neg10"):
            full = X[k] == -1; r[f"full_agree_share_{k}"] = 100 * full.mean()
            r[f"flip_full_{k}"] = 100 * X[full].flip.mean(); r[f"flip_rest_{k}"] = 100 * X[~full].flip.mean()
        out[fmt] = r; print(fmt, json.dumps(r, default=float))
    return out


def part_d():
    items = json.load(open(os.path.join(HOME, "items_v3.json")))["tasks"]; out = {}
    for t in TASKS:
        r = []
        for it in items[t]:
            a, b = it["prompts"]["baseline"], it["prompts"]["lex_typo"]; body = it["body"]
            ia, ib = a.replace(body, " ").split(), b.replace(body, " ").split()
            if len(ia) != len(ib):
                r.append(None); continue
            core = lambda w: re.sub(r"[^A-Za-z]", "", w)
            ch = sum(x != y for x, y in zip(ia, ib)); cc = sum(sum(p != q for p, q in zip(x, y)) for x, y in zip(ia, ib))
            r.append((ch, len(ia), sum(len(core(w)) >= 4 for w in ia), cc, sum(map(len, ia))))
        ok = np.array([x for x in r if x is not None], float)
        out[t] = dict(n=len(r), parsed=len(ok), changed_words=ok[:, 0].mean(), words=ok[:, 1].mean(), eligible=ok[:, 2].mean(),
                      changed_chars=ok[:, 3].mean(), chars=ok[:, 4].mean(), share_words=100 * (ok[:, 0] / ok[:, 1]).mean(),
                      share_chars=100 * (ok[:, 3] / ok[:, 4]).mean())
        print(t, {k: round(float(v), 2) for k, v in out[t].items()})
    print(items["mnli"][0]["prompts"]["lex_typo"][-260:])
    return out


if __name__ == "__main__":
    fn = os.path.join(CHK, "r9check.json"); S = json.load(open(fn)) if os.path.exists(fn) else {}
    for p in (sys.argv[1] if len(sys.argv) > 1 else "abdc"):
        print(f"=== part {p}", flush=True)
        S[p] = globals()[f"part_{p}"](); json.dump(S, open(fn, "w"), indent=1, default=float)
