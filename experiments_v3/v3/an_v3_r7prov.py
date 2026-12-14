"""Provenance of auxiliary numbers of the paper (internal review round 7; CPU only; writes only analysis_v3/checks/r7prov.json).
A. Share of the label probability on the parenthesized form, Llama 3.1-8B-Instruct, bfloat16, BBH discovery items
   (Section 3.5): median over the baseline rows and over the ten conditions.
B. Baseline answers of NF4 Llama 3.1 that differ between float16 and bfloat16 compute (1,500 MultiNLI items, Section 4.7).
C. Words changed by lex_typo per item (Section 3.4): whitespace tokens of the instruction that differ from the baseline
   instruction, and the number of instruction tokens with at least four characters.
D. Answers changed by the quarter masks against the mid layout without a mask (MultiNLI discovery items, Section 4.8).
E. Share of the attention projections among the weights of the linear layers of the decoder (Section 4.7), from the
   model configs.
F. Number of answer options and the mean chance level per task (Section 3.3, Table 1).
G. Self-checks of the masked forward pass in the run logs (Appendix E.6).
H. Base models: share of (prompt, letter) pairs whose bare and parenthesized one-token forms are kept, without and with
   the answer cue (Appendix C.2), and MultiNLI struct_inst_first prompts that end with a space (Appendix C.1).
I. Qwen 2.5 base, ARC, no answer cue: share of the most frequent predicted letter and median label mass under the
   baseline and ctx_role (Section 4.6)."""
import glob, json, os, re
import numpy as np, pandas as pd
from an_v3_core import PERT, RES, OUTD, HOME

CHK = os.path.join(OUTD, "checks"); out = {}
rd = lambda fn: [json.loads(l) for l in open(fn)]

# A
R = pd.DataFrame(rd(os.path.join(RES, "llama31-8b-it", "bf16", "bbh_date_disc.jsonl")))
def paren_share(r):
    pb = sum(np.exp(v) for v in r["lp_bare"].values() if v is not None)
    pp = sum(np.exp(v) for v in r["lp_paren"].values() if v is not None)
    return pp / (pb + pp)
R["ps"] = R.apply(paren_share, axis=1)
out["A_paren_share_llama_bf16_bbh"] = dict(baseline_median=float(R[R.cond == "baseline"].ps.median()),
                                           ten_conditions_median=float(R[R.cond.isin(["baseline"] + PERT)].ps.median()),
                                           all_conditions_median=float(R.ps.median()), n_rows=len(R))

# B
P = {}
for f in ("nf4", "nf4_bf16"):
    d = pd.concat([pd.DataFrame(rd(os.path.join(RES, "llama31-8b-it", f, f"mnli_{s}.jsonl"))) for s in ("disc", "rep")])
    d = d[d.cond == "baseline"]; P[f] = d.assign(key=d.set + "|" + d.idx.astype(str)).set_index("key").pred
J = pd.concat(P, axis=1, join="inner")
out["B_nf4_fp16_vs_bf16_compute"] = dict(n=len(J), differ=int((J.nf4 != J.nf4_bf16).sum()))

# C and F and H(186)
items = json.load(open(os.path.join(HOME, "items_v3.json")))["tasks"]
typo, opts = {}, {}
for t in ("mnli", "bbh_date", "arc"):
    ch, el = {"disc": [], "all": []}, {"disc": [], "all": []}
    for it in items[t]:
        b, ty, body = it["prompts"]["baseline"], it["prompts"].get("lex_typo"), it["body"]
        if ty is None or not b.startswith(body) or not ty.startswith(body):
            continue
        ib, it_ = b[len(body):].split(), ty[len(body):].split()
        if len(ib) != len(it_):
            continue
        n_ch = sum(x != y for x, y in zip(ib, it_)); n_el = sum(len(x) >= 4 for x in ib)
        for k in ("disc", "all"):
            if k == "all" or it["set"] == "disc":
                ch[k].append(n_ch); el[k].append(n_el)
    typo[t] = {k: dict(n=len(ch[k]), mean_changed=float(np.mean(ch[k])), eligible=sorted(set(el[k]))) for k in ch}
    nl = pd.Series([len(it["labels"]) for it in items[t]]); nd = pd.Series([len(it["labels"]) for it in items[t] if it["set"] == "disc"])
    opts[t] = dict(counts_all=nl.value_counts().sort_index().to_dict(), counts_disc=nd.value_counts().sort_index().to_dict(),
                   chance_disc=float((1 / nd).mean()), chance_all=float((1 / nl).mean()),
                   letters=sorted({L for it in items[t] for L in it["labels"]}))
out["C_typo_words"] = typo
out["F_options"] = {t: {k: ({str(a): int(b) for a, b in v.items()} if isinstance(v, dict) else v) for k, v in o.items()} for t, o in opts.items()}
sp = {s: sum(it["prompts"]["struct_inst_first"].endswith(" ") for it in items["mnli"] if s == "all" or it["set"] == s)
      for s in ("disc", "rep", "all")}
out["H_mnli_struct_inst_first_trailing_space"] = sp

# D
qd = []
for m in ("llama31-8b-it", "gemma2-9b-it", "qwen25-7b-it"):
    for f in ("bf16", "nf4"):
        d = pd.DataFrame(rd(os.path.join(RES, m, f, "mnli_disc_mask.jsonl")))
        Pm = d.pivot(index="idx", columns="cond", values="pred")
        for q in range(4):
            for mk in ("mbody", "mfill"):
                c = f"rng_q{q}_{mk}"
                if c in Pm:
                    qd.append(dict(model=m, fmt=f, quarter=q + 1, mask=mk, changed=int((Pm[c] != Pm["ctl_mid_none"]).sum())))
Q = pd.DataFrame(qd)
out["D_quarter_masks"] = dict(rows=qd, max_changed_by_quarter=Q.groupby("quarter").changed.max().to_dict())

# E
from huggingface_hub import snapshot_download
sh = {}
for repo in ("unsloth/Meta-Llama-3.1-8B-Instruct", "allenai/OLMo-2-1124-7B-Instruct"):
    c = json.load(open(os.path.join(snapshot_download(repo, local_files_only=True, allow_patterns=["config.json"]), "config.json")))
    h, L, I = c["hidden_size"], c["num_hidden_layers"], c["intermediate_size"]
    nq = c["num_attention_heads"]; nkv = c.get("num_key_value_heads", nq); hd = c.get("head_dim") or h // nq
    attn = L * (h * nq * hd + 2 * h * nkv * hd + nq * hd * h); mlp = L * 3 * h * I
    sh[repo] = dict(attn=attn, mlp=mlp, share_attn=attn / (attn + mlp))
out["E_attention_share"] = sh

# G
hv, be = [], []
for fn in glob.glob(os.path.join(HOME, "logs", "v3", "*.log")):
    for l in open(fn, errors="ignore"):
        m = re.search(r"self-check: hook vs direct ([0-9.e-]+), body mask effect ([0-9.e-]+)", l)
        if m:
            hv.append(float(m.group(1))); be.append(float(m.group(2)))
out["G_mask_selfcheck"] = dict(n=len(hv), max_hook_vs_direct=max(hv) if hv else None, min_body_mask_effect=min(be) if be else None)

# H (answer forms kept for base models): moved to an_v3_r8check.py part f. The stored scores do not record which forms
# were kept, so the earlier version of this part could not measure it.

# I
ts = {}
for f in ("bf16", "nf4"):
    d = pd.DataFrame(rd(os.path.join(RES, "qwen25-7b-base", f, "arc_disc.jsonl")))
    for c in ("baseline", "ctx_role"):
        v = d[d.cond == c].pred.value_counts(normalize=True)
        ts[f"{f}|{c}"] = dict(top=str(v.index[0]), share=float(v.iloc[0]), mass_median=float(d[d.cond == c].mass_any.median()))
out["I_qwen_base_arc_ctx_role_top_share"] = ts

json.dump(out, open(os.path.join(CHK, "r7prov.json"), "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float)[:6000])
