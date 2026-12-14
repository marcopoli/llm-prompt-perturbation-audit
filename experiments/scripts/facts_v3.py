"""Fact sheet of the v3 results: every number needed for the Results section, grouped by subsection, written from
the analysis outputs (no hand-copied numbers). Run locally with V3HOME pointing to the synced copy.
Output: analysis/facts.md
"""
import json, os
import numpy as np, pandas as pd

HOME = os.environ.get("V3HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
A = os.path.join(HOME, "analysis")
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 40)
OUT = []


PERT9 = ["lex_rewrite", "lex_typo", "lex_lowercase", "struct_inst_first", "ctx_role", "ctx_irrelevant", "fmt_caps",
         "fmt_separators", "instruction_rewrite"]
CORE_IT = ["llama31-8b-it", "gemma2-9b-it", "qwen25-7b-it"]
IT15 = CORE_IT + ["llama32-3b-it", "gemma2-2b-it", "qwen25-3b-it", "qwen25-14b-it", "mistral-7b-it", "olmo2-7b-it",
                  "olmo2-13b-it", "phi35-mini-it", "falcon3-7b-it", "granite31-8b-it", "yi15-9b-it", "smollm2-1.7b-it"]
LADDER5 = ["qwen25-0.5b-it", "qwen25-1.5b-it", "qwen25-0.5b-base", "qwen25-1.5b-base", "qwen25-3b-base"]


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[o]).clip(max=1.0)
    out = np.empty(m); out[o] = adj
    return out


def h(t):
    OUT.append(f"\n## {t}\n")


def show(df, cols=None, r=2):
    if df is None or len(df) == 0:
        OUT.append("(no data yet)\n"); return
    d = df[cols] if cols else df
    OUT.append("```\n" + d.round(r).to_string(index=False) + "\n```\n")


def rd(name):
    fn = os.path.join(A, name)
    if not os.path.exists(fn):
        return None
    return pd.read_csv(fn) if name.endswith(".csv") else json.load(open(fn))


def s41():
    h("4.1 Baseline fit (discovery set; replication accuracy in the second table)")
    B = rd("baseline_fit.csv")
    if B is None:
        return show(None)
    cols = [c for c in ["model", "fmt", "task", "acc_base", "top_label", "top_share", "norm_entropy", "mass_any",
                        "noise_flip", "noise_lp_med"] if c in B]
    show(B[B.set == "disc"].sort_values(["model", "task", "fmt"]), cols)
    show(B[B.set == "rep"].sort_values(["model", "task", "fmt"]), ["model", "fmt", "task", "acc_base", "top_share"])
    C = rd("cells.csv")
    if C is not None:
        X = C[C.model.isin(CORE_IT) & (C.rule == "any")]
        OUT.append(f"- core instruct, median label mass under the baseline: min {X.mass_base.min():.5f} "
                   f"(over models, formats, tasks, both sets)\n")
        Y = X[X.cond.isin(PERT9)]
        OUT.append(f"- core instruct, median label mass under the nine perturbations: min {Y.mass.min():.4f}; "
                   f"cells below 0.96:\n")
        show(Y[Y.mass < .96].sort_values("mass"), ["model", "fmt", "task", "set", "cond", "mass"], 4)
        OUT.append(f"- min over the other cells: {Y[Y.mass >= .96].mass.min():.4f}\n")
    d = B[B.set == "disc"]
    for f in ("bf16", "nf4"):
        x = d[d.fmt == f]
        if len(x) and "noise_flip" in x:
            OUT.append(f"- noise floor {f}: flip {x.noise_flip.min():.2f}-{x.noise_flip.max():.2f}% ; "
                       f"median |dlp| {x.noise_lp_med.min():.3f}-{x.noise_lp_med.max():.3f} nats\n")
    # the 15 instruction-tuned models of Section 4.4 (discovery set): fit, format differences, label mass
    D = d[d.task.isin(["mnli", "bbh_date", "arc"])]
    X = D[D.model.isin(IT15)]
    if X.model.nunique() == 15:
        OUT.append("\n**15 instruction-tuned models (discovery set)**\n")
        for (f, t), g in X.groupby(["fmt", "task"]):
            lo, hi = g.loc[g.acc_base.idxmin()], g.loc[g.acc_base.idxmax()]
            OUT.append(f"- {f} {t}: accuracy {lo.acc_base:.2f} ({lo.model}) to {hi.acc_base:.2f} ({hi.model}); "
                       f"largest top share {g.top_share.max():.2f} ({g.loc[g.top_share.idxmax(), 'model']}); "
                       f"lowest median label mass {g.mass_any.min():.3f} ({g.loc[g.mass_any.idxmin(), 'model']})\n")
        P = X.pivot_table(index=["model", "task"], columns="fmt", values="acc_base")
        P["diff"] = P.nf4 - P.bf16
        OUT.append(f"- baseline NF4 - bf16 (pp): |diff| <= 2 for {int((P['diff'].abs() <= 2).sum())} of {len(P)} "
                   f"model-task pairs; |diff| >= 3:\n")
        show(P[P["diff"].abs() >= 3].reset_index().sort_values("diff"), ["model", "task", "bf16", "nf4", "diff"], 2)
        T15 = X.pivot_table(index=["model", "task"], columns="fmt", values="top_share")
        OUT.append("- top share (largest share of one predicted label) for these pairs:\n")
        show(T15.loc[P[P["diff"].abs() >= 3].index].reset_index(), None, 1)
        OUT.append("- median label mass below 0.9 under the baseline prompt:\n")
        show(X[X.mass_any < .9].sort_values("mass_any"), ["model", "fmt", "task", "acc_base", "mass_any", "mass_bare"], 3)
    if "noise_flip" in D:
        groups = (("core instruct", CORE_IT), ("12 further instruct", [m for m in IT15 if m not in CORE_IT]),
                  ("5 ladder", LADDER5), ("all models", sorted(D.model.unique())))
        for name, ms in groups:
            for f in ("bf16", "nf4"):
                for sset in ("disc", "rep"):
                    g = B[(B.set == sset) & B.task.isin(["mnli", "bbh_date", "arc"]) & B.model.isin(ms) & (B.fmt == f)]
                    g = g.dropna(subset=["noise_flip"])
                    if len(g):
                        mx = g.loc[g.noise_flip.idxmax()]
                        g2 = g.drop(index=mx.name)
                        sec = f"; next {g2.noise_flip.max():.2f}" if len(g2) else ""
                        OUT.append(f"- noise {name} {f} {sset}: flip {g.noise_flip.min():.2f} to {g.noise_flip.max():.2f} "
                                   f"({mx.model} {mx.task}, n {int(mx.noise_n)}){sec}; median lp change "
                                   f"{g.noise_lp_med.min():.4f} to {g.noise_lp_med.max():.4f}\n")


def s42():
    h("4.2 Primary effects, replication, equivalence, format interaction")
    C = rd("cells.csv")
    if C is None:
        return show(None)
    for fam in sorted(f for f in C.family.dropna().unique() if f):
        F = C[C.family == fam]
        sig = F[F.p_holm < .05]
        OUT.append(f"\n**{fam}**: {len(F)} tests, Holm-significant {len(sig)} (impr {int((sig.delta > 0).sum())}, "
                   f"harm {int((sig.delta < 0).sum())}); underpowered (b+c<20) {int(((F.b + F.c) < 20).sum())}; "
                   f"TOST p<.05 unadjusted {int((F.p_tost < .05).sum())}; pooled-162 significant {int((F.p_holm162 < .05).sum())}\n")
        cols = [c for c in ["model", "task", "cond", "acc_base", "acc", "delta", "delta_lo_t", "delta_hi_t", "b", "c", "flip",
                            "p_holm", "p_holm162", "mass", "mass_base"] if c in sig]
        show(sig.sort_values("p_holm"), cols, 4)
    R = rd("replication.csv")
    if R is not None and len(R):
        OUT.append("\n**Replication** (sign same and Holm p<.05)\n")
        show(R, [c for c in ["family", "model", "task", "cond", "delta_disc", "delta_rep", "delta_rep_lo", "delta_rep_hi",
                             "n_rep", "b_rep", "c_rep", "p_rep_holm", "replicated"] if c in R], 4)
    R54 = C[(C.set == "rep") & C.model.isin(CORE_IT) & C.task.isin(["mnli", "arc"]) & C.cond.isin(PERT9)].copy()
    if len(R54):
        OUT.append("\n**All 54 replication cells per format (exact McNemar, Holm per format and rule; descriptive)**\n")
        for (f, r), g in R54.groupby(["fmt", "rule"]):
            R54.loc[g.index, "p_holm54"] = holm(g.p)
        for (f, r), g in R54.groupby(["fmt", "rule"]):
            sig = g[g.p_holm54 < .05]
            OUT.append(f"- {f}/{r}: {len(g)} cells, Holm-significant {len(sig)} (MNLI {int((sig.task == 'mnli').sum())}, "
                       f"ARC {int((sig.task == 'arc').sum())})\n")
        show(R54[R54.p_holm54 < .05].sort_values(["fmt", "rule", "p_holm54"]),
             ["fmt", "rule", "model", "task", "cond", "delta", "b", "c", "p_holm54"], 4)
    if "eq_family" in C:
        E = C[C.eq_family.fillna("") != ""]
        for fam, g in E.groupby("eq_family"):
            OUT.append(f"- {fam}: {int((g.p_tost_holm < .05).sum())}/{len(g)} equivalent within +-2 pp (Holm)\n")
        show(E[E.p_tost_holm < .05], ["eq_family", "model", "task", "cond", "delta", "b", "c", "n", "p_tost_holm"], 4)
    I = rd("format_interaction.csv")
    if I is not None and len(I):
        OUT.append("\n**Format x perturbation interaction** (NF4 effect minus bf16 effect; exact sign-flip test)\n")
        for (s, r), g in I.groupby(["set", "rule"]):
            OUT.append(f"- {s}/{r}: {int((g.p_holm < .05).sum())}/{len(g)} Holm-significant\n")
        show(I[I.p_holm < .05].sort_values(["set", "rule", "p_holm"]),
             ["set", "rule", "model", "task", "cond", "delta_nf4", "delta_bf16", "diff", "n_nonzero", "p_holm"], 4)


def s43():
    h("4.3 Task asymmetry (discovery + replication pooled)")
    T = rd("task_asymmetry.csv")
    show(T.sort_values(["model", "fmt", "task"]) if T is not None else None)
    TC = rd("task_asymmetry_cells.csv")
    if TC is not None and len(TC):
        OUT.append("\n**Per-cell effects (pp), discovery and replication pooled; Holm over the nine edits**\n")
        X = TC[TC.model.str.endswith("-it")].copy()
        X["v"] = X.apply(lambda r: f"{r.delta:+.1f}{'*' if r.p_holm9 < .05 else ''}", axis=1)
        show(X.pivot_table(index=["model", "fmt", "cond"], columns="task", values="v", aggfunc="first").reset_index())
    F = rd("extra_summary.json")
    if F and F.get("format_flip_auc"):
        OUT.append("\n**bf16 baseline margin predicting a changed baseline answer in NF4 (AUROC, item-clustered CI)**\n")
        for t, v in F["format_flip_auc"].items():
            OUT.append(f"- {t}: n={v['n']}, flips={v['flips']}, AUROC {v['auc']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]; "
                       f"by model {{{', '.join(f'{k}: {x:.3f}' for k, x in v['by_model'].items())}}}; changed/n by model "
                       f"{v.get('by_model_changed', 'not recorded')}\n")


def s44():
    h("4.4 Recovery versus fragility")
    S = rd("rel_summary.json")
    if not S:
        return show(None)
    for k, v in S.get("relation15", {}).items():
        OUT.append(f"- {k}: " + ", ".join(f"{a}={(round(b, 3) if isinstance(b, float) else b)}" for a, b in v.items()
                                         if a != "points") + "\n")
    for k, v in S.get("relation15_mass05", {}).items():
        OUT.append(f"- sensitivity without median label mass < 0.5, {k}: " + ", ".join(
            f"{a}={(round(b, 3) if isinstance(b, float) else b)}" for a, b in v.items() if a != "points") + "\n")
    for k, v in S.get("relation15_family", {}).items():
        OUT.append(f"- family level (ten family means), {k}: " + ", ".join(
            f"{a}={(round(b, 3) if isinstance(b, float) else b)}" for a, b in v.items()) + "\n")
    for k, v in S.get("relation15_no_smollm2", {}).items():
        OUT.append(f"- sensitivity without SmolLM2, {k}: " + ", ".join(
            f"{a}={(round(b, 3) if isinstance(b, float) else b)}" for a, b in v.items() if a != "points") + "\n")
    for k in ("pool", "pool_holm", "pool_every_rho", "blackbox_proxy_auc", "blackbox_proxy", "pool_cand0"):
        if k in S:
            OUT.append(f"\n**{k}**\n")
            v = S[k]
            if isinstance(v, list):
                show(pd.DataFrame(v), r=3)
            elif all(isinstance(x, dict) for x in v.values()):
                show(pd.DataFrame(v).T.reset_index().rename(columns={"index": "key"}), r=4)
            else:
                show(pd.DataFrame([v]), r=4)
    T = rd("pool_tests.csv")
    if T is not None:
        OUT.append("\n**pool_tests.csv: tests with p_Holm < 0.05 (Holm over the 63 tests of a format and reference)**\n")
        show(T[T.p_holm < .05], r=4)
    Z = rd("pool_cand0.csv")
    if Z is not None:
        Z["changed_pct"] = 100 * Z.changed / Z.n
        Z["delta_diff"] = Z.delta_pool - Z.delta_main
        OUT.append("\n**pool_cand0.csv: candidate 0 against the main run (changed predictions in %, effect pool - main in pp)**\n")
        show(Z.groupby(["fmt", "model", "task"]).agg(max_changed_pct=("changed_pct", "max"),
                                                     base_changed_pct=("changed_pct", "first"),
                                                     max_abs_delta_diff=("delta_diff", lambda x: x.abs().max())).reset_index(), r=2)
    E = rd("pool_effects.csv")
    if E is not None:
        E["p_holm"] = np.nan
        for _, g in E.groupby(["fmt", "cand"]):
            E.loc[g.index, "p_holm"] = holm(g.p.values)
        C = rd("cells.csv")
        C = C[(C.rule == "any") & (C.set == "disc") & C.family.isin(["confirm81_bf16_any", "confirm81_nf4_any"]) & (C.p_holm < .05)]
        OUT.append("\n**Primary significant effects under the ten instructions (pool_effects.csv; Holm over the 63 tests of a "
                   "format and instruction)**\n")
        rows = []
        for r in C.itertuples():
            g = E[(E.model == r.model) & (E.fmt == r.fmt) & (E.task == r.task) & (E.cond == r.cond)].sort_values("cand")
            if len(g) == 0:
                rows.append(dict(model=r.model, fmt=r.fmt, task=r.task, cond=r.cond, primary=round(r.delta, 2), note="not in pool"))
                continue
            s0 = np.sign(r.delta)
            rows.append(dict(model=r.model, fmt=r.fmt, task=r.task, cond=r.cond, primary=round(r.delta, 2),
                             cand0=round(g.delta.iloc[0], 2), min=round(g.delta.min(), 2), max=round(g.delta.max(), 2),
                             median=round(g.delta.median(), 2), same_sign=int((np.sign(g.delta) == s0).sum()),
                             sig_same_sign=int(((g.p_holm < .05) & (np.sign(g.delta) == s0)).sum()),
                             sig_opposite=int(((g.p_holm < .05) & (np.sign(g.delta) == -s0)).sum()),
                             deltas=" ".join(f"{x:.1f}" for x in g.delta)))
        show(pd.DataFrame(rows))
        OUT.append("\n**All pool effects with p_Holm < 0.05 (63 tests of a format and instruction)**\n")
        show(E[E.p_holm < .05].sort_values(["fmt", "model", "task", "cond", "cand"]), r=4)


def s45():
    h("4.5 Flip prediction")
    P = rd("item_predictors.csv")
    show(P)
    X = rd("extra_summary.json")
    if X:
        for k in ("auroc", "semantic", "jsd_corr", "underpowered", "collapsed_instruct"):
            if k in X:
                OUT.append(f"\n**{k}**\n```\n{json.dumps(X[k], indent=1, default=float)}\n```\n")


def s46():
    h("4.6 Base models and answer cue")
    S = rd("rel_summary.json") or {}
    cue = S.get("base_cue", {})
    show(pd.DataFrame([dict(cfg=k, n_sig=v["n_sig"], n_improve=v["n_improve"], mean_flip=v["mean_flip"],
                            **{f"{t}_acc": x["acc_base"] for t, x in v["tasks"].items()},
                            **{f"{t}_top": x["top_share"] for t, x in v["tasks"].items()}) for k, v in cue.items()]) if cue else None)
    C = rd("cells.csv")
    if C is not None:
        from scipy.stats import spearmanr
        PE = ["lex_rewrite", "lex_typo", "lex_lowercase", "struct_inst_first", "ctx_role", "ctx_irrelevant", "fmt_caps",
              "fmt_separators", "instruction_rewrite"]
        for m in ("llama31-8b-base", "qwen25-7b-base", "gemma2-9b-base"):
            for f in ("bf16", "nf4"):
                x = C[(C.model == m) & (C.set == "disc") & (C.rule == "any") & (C.fmt == f) & C.task.isin(["mnli", "bbh_date", "arc"])
                      & C.cond.isin(PE)]
                if len(x) == 27:
                    dm = x["mass"] - x["mass_base"]; big = x[x.delta.abs() >= 10]
                    OUT.append(f"- {m} {f}: Spearman(delta, change in median label mass) = {spearmanr(x.delta.round(9), dm.round(9))[0]:.2f}; "
                               f"effects >= 10 pp: {len(big)}, same direction as the mass change: "
                               f"{int(((big.delta > 0) == ((big['mass'] - big['mass_base']) > 0)).sum())}\n")


def s47():
    h("4.7 Mechanism (logit lens, partial quantization)")
    M = rd("mech_summary.json") or {}
    show(pd.DataFrame(M["lens"]) if "lens" in M else None)
    show(pd.DataFrame(M["partial_quant"]) if "partial_quant" in M else None)


def s48():
    h("4.8 Instruction position (E7)")
    P = rd("pos_summary.json") or {}
    rows, tests, ctl = [], [], []
    for r in P.get("e7", []):
        a = r["acc"]
        rows.append(dict(model=r["model"], fmt=r["fmt"], task=r["task"], acc_last=a["att_last"], acc_first=a["att_first"],
                         **{f"k{k}": v["delta"] for k, v in r["first_gain_k"].items()},
                         sandwich=r["sandwich_vs_last"]["delta"], acc_sandwich=a["att_sandwich"],
                         mbody=r["mbody_vs_first"]["delta"], acc_mbody=a["att_first_mbody"],
                         mtail=r["mtail_vs_first"]["delta"], acc_mtail=a["att_first_mtail"],
                         mass_mtail=r.get("mass_median", {}).get("att_first_mtail"),
                         mass_min_other=min(v for c, v in r.get("mass_median", {"x": np.nan}).items() if c != "att_first_mtail"),
                         **{f"agree_{k}": v for k, v in r.get("agree_main", {}).items()}))
        T = [("first_k" + k, v) for k, v in r["first_gain_k"].items()] + \
            [(k, r[k]) for k in ("sandwich_vs_last", "mbody_vs_first", "mtail_vs_first")]
        if "ctl_mid" in r:
            T += [(f"ctl_{lay}_{mk}", r[f"ctl_{lay}"][mk]) for lay in ("mid", "pre") for mk in ("mbody", "mfill")]
            T += [(f"q{int(q) + 1}_{mk}", v[mk]) for q, v in r["ranges"].items() for mk in ("mbody", "mfill")]
            ctl.append(dict(model=r["model"], fmt=r["fmt"], acc_mid_none=a["ctl_mid_none"], acc_pre_none=a["ctl_pre_none"],
                            mid_minus_first=a["ctl_mid_none"] - a["att_first"], mid_minus_last=a["ctl_mid_none"] - a["att_last"],
                            pre_minus_first=a["ctl_pre_none"] - a["att_first"], pre_minus_last=a["ctl_pre_none"] - a["att_last"]))
        tests += [dict(model=r["model"], fmt=r["fmt"], task=r["task"], test=n, delta=v["delta"], b=v["b"], c=v["c"],
                       p=v["p"], p_holm=v.get("p_holm")) for n, v in T]
    show(pd.DataFrame(rows) if rows else None, r=3)
    OUT.append("\n**MNLI filler layouts without a mask (accuracy differences, descriptive)**\n")
    show(pd.DataFrame(ctl) if ctl else None, r=2)
    Tt = pd.DataFrame(tests)
    if len(Tt):
        OUT.append("\n**Holm family size per model x format (distinct tests)**\n")
        fam = {}
        for r in P["e7"]:      # k = 0 is the first_gain test itself; plus sandwich, body mask, end mask; 12 on MNLI
            n = len(r["first_gain_k"]) + 3 + (12 if "ctl_mid" in r else 0)
            fam[(r["model"], r["fmt"])] = fam.get((r["model"], r["fmt"]), 0) + n
        OUT.append("```\n" + "\n".join(f"{m} {f}: {n}" for (m, f), n in fam.items()) + "\n```\n")
        OUT.append("\n**all significant E7 tests (p_holm < 0.05)**\n")
        show(Tt[Tt.p_holm < .05], r=4)
        OUT.append("\n**masks in quarters 3 and 4: largest number of discordant items (b + c) per model x format**\n")
        q = Tt[Tt.test.str.match(r"q[34]_")].assign(nd=lambda x: x.b + x.c)
        show(q.groupby(["model", "fmt"]).nd.max().reset_index(), r=0)


def s49():
    h("4.9 Robustness (free-form, typo seeds, controls, ladder, formats, system block, calibration)")
    P = rd("pos_summary.json") or {}
    rows = [dict(model=r["model"], fmt=r["fmt"], task=r["task"], agree=r["agree"], none=r["none"], acc_free=r["acc_free_base"],
                 n_sig=sum(v.get("p_holm", 1) < .05 for v in r["effects"].values())) for r in P.get("e9", [])]
    OUT.append("\n**free-form (E9)**\n"); show(pd.DataFrame(rows) if rows else None)
    E9 = [r for r in P.get("e9", []) if "by_cond" in r]
    if E9:
        K = ("n", "agree", "none", "short", "unfinished", "sol", "sol_free_ok", "sol_con_ok")
        B = pd.DataFrame([dict(model=r["model"], fmt=r["fmt"], task=r["task"], cond=c, **{k: v[k] for k in K})
                          for r in E9 for c, v in r["by_cond"].items()])
        tot = B[list(K)].sum()
        OUT.append("\n**free-form totals (all cells and conditions; sol = label after at least 40 characters)**\n")
        OUT.append(f"\n{tot.to_dict()} | agree {100 * tot.agree / tot.n:.3f}% | none {100 * tot['none'] / tot.n:.3f}% | "
                   f"short {100 * tot.short / tot.n:.3f}% | sol correct free {100 * tot.sol_free_ok / tot.sol:.2f}%, "
                   f"constrained {100 * tot.sol_con_ok / tot.sol:.2f}% | disagreements {int(tot.n - tot.agree)}\n")
        OUT.append(f"\nsol by task: {B.groupby('task').sol.sum().to_dict()} | sol by condition: "
                   f"{B.groupby('cond').sol.sum().to_dict()} | BBH sol under instruction_rewrite or lex_typo: "
                   f"{int(B[(B.task == 'bbh_date') & B.cond.isin(['instruction_rewrite', 'lex_typo'])].sol.sum())}\n")
        X = B[B.sol > 0].assign(agree_pct=lambda d: 100 * d.agree / d.n,
                                sol_free_pct=lambda d: 100 * d.sol_free_ok / d.sol, sol_con_pct=lambda d: 100 * d.sol_con_ok / d.sol)
        OUT.append("\n**free-form: conditions with solution-first answers**\n")
        show(X.sort_values("sol", ascending=False), ["model", "fmt", "task", "cond", "n", "agree_pct", "none", "sol",
                                                     "sol_free_pct", "sol_con_pct"], 1)
        C = rd("cells.csv")
        C = C[(C.rule == "any") & (C.set == "disc") & C.family.isin(["confirm81_bf16_any", "confirm81_nf4_any"])]
        C = C.set_index(["model", "fmt", "task", "cond"])
        Q = pd.DataFrame([dict(model=r["model"], fmt=r["fmt"], task=r["task"], cond=c, free=v["delta"], free_p_holm=v["p_holm"],
                               con=C.loc[(r["model"], r["fmt"], r["task"], c), "delta"],
                               con_p_holm=C.loc[(r["model"], r["fmt"], r["task"], c), "p_holm"],
                               con_mass=C.loc[(r["model"], r["fmt"], r["task"], c), "mass"])
                          for r in E9 for c, v in r["effects"].items()])
        Q["diff"] = Q.free - Q.con
        OUT.append(f"\n**free-form vs constrained effects (162 cells)**: significant free {int((Q.free_p_holm < .05).sum())}, "
                   f"constrained {int((Q.con_p_holm < .05).sum())}, both {int(((Q.free_p_holm < .05) & (Q.con_p_holm < .05)).sum())}; "
                   f"Pearson r {np.corrcoef(Q.free, Q.con)[0, 1]:.3f}; mean |diff| {Q['diff'].abs().mean():.3f} pp; "
                   f"max |diff| among cells significant in both {Q[(Q.free_p_holm < .05) & (Q.con_p_holm < .05)]['diff'].abs().max():.3f} pp\n")
        show(Q[(Q.free_p_holm < .05) | (Q.con_p_holm < .05) | (Q['diff'].abs() >= 3)], None, 4)
    I = rd("items_summary.json") or {}
    OUT.append("\n**typo seeds**\n"); show(pd.DataFrame(I["typo_seeds"]) if I.get("typo_seeds") else None)
    OUT.append("\n**content-free calibration**\n"); show(pd.DataFrame(I["calibration"]) if I.get("calibration") else None)
    Ct = rd("controls.csv")
    OUT.append("\n**controls**\n")
    show(Ct, [c for c in ["model", "fmt", "task", "cond", "acc_ref", "delta", "b", "c", "p_holm_model"] if Ct is not None and c in Ct], 4)
    S = rd("rel_summary.json") or {}
    for k in ("ladder", "formats", "nosys"):
        v = S.get(k, {})
        OUT.append(f"\n**{k}**\n")
        show(pd.DataFrame([dict(cfg=a, n_sig=b["n_sig"], n_improve=b["n_improve"], mean_flip=b["mean_flip"],
                                **{f"{t}_acc": x["acc_base"] for t, x in b["tasks"].items()},
                                **{f"{t}_top": x["top_share"] for t, x in b["tasks"].items()}) for a, b in v.items()]) if v else None)
    # system block removed: paired change of the baseline (Holm over the three tasks) and every significant test
    OUT.append("\n**system block removed: baseline change (exact McNemar, Holm over 3 tasks)**\n")
    show(pd.DataFrame(S["nosys_base"]) if S.get("nosys_base") else None, None, 4)
    N = rd("nosys_tests.csv")
    if N is not None:
        OUT.append("\n**system block: significant tests (Holm over the 27 tests of a model, format and setting), "
                   "mass_cond = median label mass of the perturbed condition**\n")
        show(N[N.p_holm < .05], ["model", "fmt", "system", "task", "cond", "acc_base", "delta", "p_holm", "mass_cond", "flip"], 4)
        g = N.groupby(["model", "fmt", "system"])
        OUT.append("\n**system block: counts and correlation of the 27 deltas between settings**\n")
        cnt = g.apply(lambda x: pd.Series(dict(n_sig=int((x.p_holm < .05).sum()),
                                                 n_imp=int(((x.p_holm < .05) & (x.delta > 0)).sum()),
                                                 n_sig_mass_lt05=int(((x.p_holm < .05) & (x.mass_cond < .5)).sum()),
                                                 min_mass=x.mass_cond.min(), mean_flip=x.flip.mean()))).reset_index()
        show(cnt, None, 4)
        W = N.pivot_table(index=["model", "fmt", "task", "cond"], columns="system", values="delta").reset_index()
        OUT.append("\n```\n" + "\n".join(f"{m} {f}: pearson r = {np.corrcoef(x.default, x.removed)[0, 1]:.3f}"
                                         for (m, f), x in W.groupby(["model", "fmt"])) + "\n```\n")
        M = N.pivot_table(index=["model", "fmt", "task"], columns="system", values="mass_cond", aggfunc="min").reset_index()
        OUT.append("\n**system block: smallest median label mass over the nine perturbations, per task**\n")
        show(M, None, 4)
    # weight-format panel: paired change of the baseline against the reference format, every significant test with
    # its effect under the reference, the interaction (sign-flip test, Holm over 27), and summaries used in the text
    OUT.append("\n**weight-format panel: baseline change against the reference (exact McNemar, Holm over 3 tasks)**\n")
    FB = pd.DataFrame(S["formats_base"]) if S.get("formats_base") else None
    show(FB, None, 4)
    F = rd("formats_tests.csv")
    if F is not None and FB is not None:
        OUT.append("\n**weight-format panel: significant tests (Holm over the 27 tests of a model and format)**\n")
        show(F[F.p_holm < .05], ["model", "fmt", "ref", "task", "cond", "acc_base", "delta", "delta_ref", "p_holm",
                                 "p_int_holm", "mass_cond", "flip"], 4)
        OUT.append("\n**weight-format panel: cells whose effect differs from the reference (sign-flip, Holm over 27)**\n")
        show(F[F.p_int_holm < .05], ["model", "fmt", "ref", "task", "cond", "delta", "delta_ref", "diff", "n_nonzero",
                                     "p_int_holm"], 4)
        cnt = F.groupby(["model", "fmt", "ref"]).apply(lambda x: pd.Series(dict(
            n_sig=int((x.p_holm < .05).sum()), n_imp=int(((x.p_holm < .05) & (x.delta > 0)).sum()),
            n_int=int((x.p_int_holm < .05).sum()), max_abs_diff=x["diff"].abs().max(),
            r=np.corrcoef(x.delta, x.delta_ref)[0, 1] if x.delta_ref.notna().all() else np.nan,
            mean_flip=x.flip.mean(), min_mass=x.mass_cond.min()))).reset_index()
        OUT.append("\n**weight-format panel: counts per model, format and reference**\n"); show(cnt, None, 4)
        nit = {"mnli": 300, "bbh_date": 250, "arc": 300}
        cpb = FB[((FB.fmt == "fp16") & (FB.ref == "bf16")) | ((FB.fmt == "nf4_bf16") & (FB.ref == "nf4"))].copy()
        cpb["n_changed"] = (cpb.changed * cpb.task.map(nit) / 100).round().astype(int)
        cpt = cnt[((cnt.fmt == "fp16") & (cnt.ref == "bf16")) | ((cnt.fmt == "nf4_bf16") & (cnt.ref == "nf4"))]
        q4 = ["fp4", "int8", "awq", "gptq"]
        L = F[(F.model == "llama31-8b-it") & (F.ref == "bf16")]
        Lm = L[L.task == "mnli"]
        lb = FB[(FB.model == "llama31-8b-it") & (FB.ref == "bf16") & FB.fmt.isin(q4) & (FB.task == "mnli")]
        rw = Lm[Lm.fmt.isin(q4) & Lm.cond.isin(["lex_rewrite", "instruction_rewrite"])]
        sf = Lm[Lm.fmt.isin(q4) & (Lm.cond == "struct_inst_first")]
        ty = Lm[Lm.fmt.isin(q4 + ["fp16"]) & (Lm.cond == "lex_typo")]
        tn = Lm[Lm.fmt.isin(["nf4", "nf4_bf16"]) & (Lm.cond == "lex_typo")]
        rec = Lm[(Lm.fmt == "nf4_bf16") & (Lm.p_holm < .05) & (Lm.delta > 0)]
        OUT.append("\n**weight-format panel: summaries used in the text**\n```\n"
                   f"compute precision only (fp16 vs bf16, nf4_bf16 vs nf4): max changed baseline answers per task = "
                   f"{cpb.n_changed.max()} ({cpb.changed.max():.3f}%); max |effect difference| = {cpt.max_abs_diff.max():.3f} pp\n"
                   f"llama nf4_bf16 mnli recoveries: {sorted(rec.cond)} {rec.delta.min():.3f} to {rec.delta.max():.3f}\n"
                   f"llama fp4/int8/awq/gptq mnli baseline change: {lb.delta.min():.3f} to {lb.delta.max():.3f}; "
                   f"min p_holm {lb.p_holm.min():.4f}; top share {lb.top_share.min():.3f} to {lb.top_share.max():.3f}\n"
                   f"llama fp4/int8/awq/gptq rewrites: {rw.delta.min():.3f} to {rw.delta.max():.3f}; "
                   f"struct_inst_first {sf.delta.min():.3f} to {sf.delta.max():.3f}\n"
                   f"llama fp16/fp4/int8/awq/gptq typo: {ty.delta.min():.3f} to {ty.delta.max():.3f}, "
                   f"all significant: {bool((ty.p_holm < .05).all())}; nf4 and nf4_bf16 typo: {tn.delta.round(3).tolist()}, "
                   f"p_int_holm {tn.p_int_holm.round(4).tolist()}\n```\n")
        for m in ("llama31-8b-it", "gemma2-9b-it"):
            for t in ("mnli", "bbh_date", "arc"):
                X = F[(F.model == m) & (F.task == t) & (F.ref == "bf16")]
                P = X.pivot(index="cond", columns="fmt", values="delta")
                P.insert(0, "bf16", X.drop_duplicates("cond").set_index("cond").delta_ref)
                OUT.append(f"\n**weight-format panel: effects of {m} on {t} (pp)**\n"); show(P.reset_index(), None, 2)
    # controls of the instruction models: significant rows (Holm over all control tests of a model and format)
    if Ct is not None:
        it = Ct[Ct.model.isin(CORE_IT)]
        OUT.append("\n**controls (core instruction models): family sizes and significant tests**\n")
        OUT.append("```\n" + it.groupby(["model", "fmt"]).size().to_string() + "\n```\n")
        show(it[it.p_holm_model < .05], ["model", "fmt", "task", "cond", "acc_ref", "acc", "delta", "b", "c", "p_holm_model"], 4)
    if I.get("typo_seeds"):
        T = pd.DataFrame(I["typo_seeds"]); T = T[T.model.isin(CORE_IT)]
        T["min"] = T.deltas.apply(min); T["max"] = T.deltas.apply(max)
        key = (T.model == "llama31-8b-it") & (T.fmt == "bf16") & (T.task == "mnli")
        o = T[~key]
        OUT.append("\n**typo seeds (core instruction models)**\n```\n"
                   f"llama bf16 mnli: {T[key].deltas.iloc[0]}\n"
                   f"other cells: max |delta| = {max(o['min'].abs().max(), o['max'].abs().max()):.2f}; "
                   f"sd range {T.sd.min():.2f} to {T.sd.max():.2f}; median sd {T.sd.median():.3f} (18 cells)\n```\n")
    if I.get("calibration"):
        K = pd.DataFrame(I["calibration"]); it = K[K.model.isin(CORE_IT)]
        OUT.append("\n**calibration (core instruction models)**\n```\n"
                   f"mean |delta| higher after calibration: {int((it.mean_abs_delta_cal > it.mean_abs_delta).sum())} of {len(it)}\n"
                   f"baseline lower / equal / higher: {int((it.acc_base_cal < it.acc_base).sum())} / "
                   f"{int((it.acc_base_cal == it.acc_base).sum())} / {int((it.acc_base_cal > it.acc_base).sum())}\n```\n")


def checks_r4():
    """Checks added after internal review round 4 (an_v3_repcheck.py; outputs in analysis/checks)."""
    h("Checks after internal review round 4: replication items alone; format interaction across the 15 models")
    TA = rd("checks/repcheck_task_asymmetry_cells.csv"); PQ = rd("checks/repcheck_partial_quant.csv")
    I = rd("checks/interaction15_disc.csv"); B = rd("checks/interaction15_baselines.csv")
    if TA is not None:
        t = TA[TA.model.isin(CORE_IT)]
        g = t.groupby(["model", "fmt", "task"]).apply(lambda x: pd.Series(dict(
            n=x.n.iloc[0], acc_base=x.acc_base.iloc[0], mean_abs=x.delta.abs().mean(),
            max_rewrite=x[x.cond.isin(["lex_rewrite", "instruction_rewrite"])].delta.max(),
            n_sig=int((x.p_holm9 < .05).sum()),
            sig=" ".join(f"{c}:{d:+.1f}" for c, d, p in zip(x.cond, x.delta, x.p_holm9) if p < .05)))).reset_index()
        OUT.append("\n**task asymmetry, replication items only (Holm over the nine edits)**\n")
        show(g, r=2)
    if PQ is not None:
        cols = ["model", "config", "n", "acc_base", "top_label", "top_share", "d_acc_vs_bf16", "p_holm_acc_vs_bf16",
                "d_share_vs_bf16", "p_holm_share_vs_bf16", "n_changed_vs_bf16"] + PERT9
        OUT.append("\n**partial quantization, MNLI replication items only (Holm over the nine edits; baseline vs bf16: "
                   "Holm over the configurations, separately for accuracy and share)**\n")
        show(PQ[[c for c in cols if c in PQ]], r=3)
        sig = PQ.apply(lambda r: " ".join(f"{c}:{r[c]:+.1f}" for c in PERT9 if r[f"p_holm_{c}"] < .05), axis=1)
        show(PQ[["model", "config"]].assign(sig=sig))
    if I is not None and B is not None:
        OUT.append("\n**NF4 vs bfloat16, 15 instruction models, discovery items: baselines (Holm over 3 tasks)**\n")
        show(B[["model", "task", "acc_bf16", "acc_nf4", "delta", "p_holm", "changed", "top_bf16", "top_nf4"]], r=3)
        s = I[I.p_int_holm < .05]
        OUT.append("\n**cells whose effect differs between the formats (exact sign-flip test, Holm over 27 cells of a model)**\n")
        show(s[["model", "task", "cond", "delta_bf16", "delta_nf4", "diff", "n_nonzero", "p_int_holm"]], r=4)
        big = B[B.delta.abs() > 10]
        OUT.append("```\n"
                   f"significant cells: {len(s)} in {s.model.nunique()} models; baseline changes > 10 pp: {len(big)} of {len(B)} "
                   f"pairs, all significant: {bool((big.p_holm < .05).all())}; significant baseline changes: {int((B.p_holm < .05).sum())}\n"
                   f"cells in models with a MNLI baseline change > 10 pp: {int(s.model.isin(big[big.task == 'mnli'].model).sum())}\n```\n")


def checks_r5():
    """Checks added after internal review round 5 (an_v3_r5check.py and recomputations from stored outputs)."""
    h("Checks after internal review round 5: Holm over 405 interaction cells, logit scale, free-form Holm over 81, AUROC "
      "intervals within single models, proxy without the shared instruction, pool split variability")
    I = rd("checks/interaction15_disc.csv")
    if I is not None:
        I = I.assign(p_holm405=holm(I.p_int.values))
        s = I[I.p_holm405 < .05]
        OUT.append("\n**format interaction, 15 models, Holm over all 405 cells**\n")
        show(s[["model", "task", "cond", "delta_bf16", "delta_nf4", "n_nonzero", "p_int_holm", "p_holm405"]], r=4)
    F = rd("format_interaction.csv"); BF = rd("baseline_fit.csv")
    if F is not None and BF is not None:
        lg = lambda q: np.log(q / (1 - q))
        s = F[(F.p_holm < .05) & (F.rule == "any")].copy()
        def lv(r, f):
            a = BF[(BF.model == r.model) & (BF.task == r.task) & (BF.set == r.set) & (BF.fmt == f)].acc_base.iloc[0] / 100
            return lg(a + r[f"delta_{f}"] / 100) - lg(a)
        s["logit_bf16"] = s.apply(lambda r: lv(r, "bf16"), axis=1); s["logit_nf4"] = s.apply(lambda r: lv(r, "nf4"), axis=1)
        s["opposite"] = np.sign(s.logit_bf16) * np.sign(s.logit_nf4) < 0
        s["ratio"] = s[["logit_bf16", "logit_nf4"]].abs().max(axis=1) / s[["logit_bf16", "logit_nf4"]].abs().min(axis=1)
        OUT.append("\n**significant cells of Table A.3 on the logit scale (effect = logit(acc_base + delta) - logit(acc_base))**\n")
        show(s[["model", "task", "set", "cond", "delta_bf16", "delta_nf4", "logit_bf16", "logit_nf4", "opposite", "ratio"]], r=3)
        OUT.append(f"\nsmallest ratio among same-sign cells: {s[~s.opposite].ratio.min():.2f}\n")
    P = rd("pos_summary.json")
    if P and P.get("e9"):
        rows = []
        for f in ("bf16", "nf4"):
            X = [(r["model"], r["task"], c, v) for r in P["e9"] if r["fmt"] == f for c, v in r["effects"].items()]
            ph = holm([v["p"] for *_, v in X])
            rows += [dict(fmt=f, model=m, task=t, cond=c, delta=v["delta"], p27=v["p_holm"], p81=q)
                     for (m, t, c, v), q in zip(X, ph) if q < .25 or v["p_holm"] < .05]
        OUT.append("\n**free-form effects, Holm over the 81 tests of a format (p81) and over the 27 tests of a model (p27)**\n")
        show(pd.DataFrame(rows), r=4)
    for f, title in (("checks/r5check_auroc_single_model.csv", "flip AUROC of the negated margin within single models"),
                     ("checks/r5check_format_flip_single_model.csv", "format-change AUROC within single models"),
                     ("checks/r5check_pool_split_quantiles.csv", "instruction pool, MNLI, 1,000 further splits")):
        X = rd(f)
        if X is not None:
            OUT.append(f"\n**{title}** ({f})\n"); show(X, r=3)
    C = rd("checks/r5check_proxy_without_shared.json")
    if C:
        OUT.append("\n**black-box proxy with ten and with nine instructions (without the shared one)**\n```\n"
                   + "\n".join(f"{f}: " + ", ".join(f"{k} {v if isinstance(v, list) else round(v, 4)}" for k, v in r.items())
                                for f, r in C.items()) + "\n```\n")


def checks_r6():
    """Checks added after internal review round 6 (an_v3_r6check.py)."""
    h("Checks after internal review round 6: free-form disagreements by label position; numerical noise with the answer cue")
    R = rd("checks/r6check_free_disagreements.json")
    if R:
        OUT.append("```\n" + ", ".join(f"{k} {v}" for k, v in R.items() if k != "cue_noise") + "\n```\n")
        if R.get("cue_noise"):
            OUT.append("\n**numerical flip rate of the base-model runs with the answer cue (%)**\n")
            show(pd.DataFrame(R["cue_noise"]), r=3)


def checks_r7():
    """Checks added after internal review round 7 (an_v3_r7check.py, an_v3_r7prov.py, an_v3_r7prov_cast.py) and values of the
    text that are computed here from existing outputs."""
    h("Checks after internal review round 7")
    R = rd("checks/r7check_free_early.json")
    if R:
        OUT.append("\n**free-form labels within the first 40 characters that differ from the constrained prediction**\n")
        OUT.append("```\n" + json.dumps(R, indent=1) + "\n```\n")
    OUT.append("\n(The cross-fit stream and the filler tests of round 7 are replaced by parts a and b of round 8 below.)\n")
    B = rd("checks/r7check_boot_precision.csv")
    if B is not None:
        OUT.append("\n**Monte Carlo precision: intervals of the earlier resample numbers (B_paper) against 10,000 resamples "
                   "(seed 71); the paper now uses 10,000 resamples for every AUROC interval**\n")
        show(B[["kind", "fmt", "model", "task", "auc", "B_paper", "lo_paper", "hi_paper", "lo_10k", "hi_10k"]], r=4)
    P = rd("checks/r7prov.json")
    if P:
        OUT.append("\n**provenance of auxiliary values (r7prov.json)**\n")
        for k, v in P.items():
            if k == "D_quarter_masks":
                OUT.append(f"- {k}: max changed answers by quarter {v['max_changed_by_quarter']}\n")
                show(pd.DataFrame(v["rows"]).pivot_table(index=["model", "fmt"], columns="quarter", values="changed",
                                                         aggfunc="max").reset_index(), r=0)
            else:
                OUT.append(f"- {k}: `{json.dumps(v, default=float)}`\n")
    c = os.path.join(A, "checks", "r7prov_fp16_cast.txt")
    if os.path.exists(c):
        OUT.append("\n**bfloat16 to float16 cast of the checkpoints (an_v3_r7prov_cast.py)**\n```\n" + open(c).read().strip() + "\n```\n")
    S = rd("rel_summary.json")
    if S:
        OUT.append("\n**Granite-3.1 and Yi-1.5 left out on BBH: cross-fitted p, Holm with the MultiNLI and ARC results of all 15 models**\n")
        for f in ("bf16", "nf4"):
            p = [S["relation15"][f"{f}_mnli"]["x10k_perm_p"], S["relation15_mass05"][f"{f}_bbh_date"]["x10k_perm_p"],
                 S["relation15"][f"{f}_arc"]["x10k_perm_p"]]
            OUT.append(f"- {f}: rho {S['relation15_mass05'][f'{f}_bbh_date']['rho']:.3f}, cross-fitted "
                       f"{S['relation15_mass05'][f'{f}_bbh_date']['x10k_mean']:.3f}, p {p[1]:.4f}, p_Holm {holm(p)[1]:.4f}\n")
    I = rd("item_predictors.csv")
    if I is not None:
        e = I[[c for c in I.columns if c.startswith("auc_entropy_")]].values.ravel()
        OUT.append(f"\n**AUROC within single models**: entropy over all tasks {I.auc_entropy.min():.4f} to {I.auc_entropy.max():.4f}, "
                   f"within a task {np.nanmin(e):.4f} to {np.nanmax(e):.4f}; baseline incorrectness {I.auc_wrong.min():.4f} to "
                   f"{I.auc_wrong.max():.4f}\n")
    L = rd("lens_curves.csv")
    if L is not None:
        l = L[(L.model == "llama31-8b-it") & (L.task == "mnli")].pivot(index="layer", columns="fmt", values=["acc", "share_A"])
        OUT.append("\n**logit lens, Llama 3.1, MultiNLI (accuracy and share of A by layer)**\n")
        show(l.loc[[16, 17, 18, 27, 28, 29, 32]].reset_index(), r=2)
        OUT.append(f"accuracy up to layer 17: {L[(L.model == 'llama31-8b-it') & (L.task == 'mnli') & (L.layer <= 17)].acc.min():.2f} to "
                   f"{L[(L.model == 'llama31-8b-it') & (L.task == 'mnli') & (L.layer <= 17)].acc.max():.2f}\n")
        o = L[(L.model == "olmo2-7b-it") & (L.task == "mnli")].pivot(index="layer", columns="fmt", values=["acc", "share_B"])
        OUT.append("\n**logit lens, OLMo 2-7B, MultiNLI (layers 25 to 32)**\n")
        show(o.loc[25:32].reset_index(), r=2)
    Bc = rd("base_cue_cells.csv")
    if Bc is not None:
        OUT.append("\n**base models with the answer cue: mean flip rate per task (%)**\n")
        show(Bc[Bc.cue == True].groupby(["model", "fmt", "task"]).flip.mean().reset_index(), r=2)
    C = rd("cells.csv")
    if C is not None:
        q = C[(C.model == "qwen25-7b-base") & (C.cond.isin(["struct_inst_first", "ctx_role"])) & (C.rule == "any") & (C.set == "disc")]
        OUT.append("\n**Qwen 2.5 base without the cue: struct_inst_first and ctx_role (median label mass of the condition and baseline)**\n")
        show(q[["fmt", "task", "cond", "acc_base", "delta", "mass", "mass_base"]], r=3)


def checks_r8():
    h("Checks after internal review round 8")
    S = rd("checks/r8check.json")
    if S:
        if "a" in S:
            OUT.append("\n**cross-fitted relation in bfloat16 over 20 random streams (10,000 splits, 100,000 permutations each): "
                       "[min, mean, max]**\n")
            for t, v in S["a"].items():
                OUT.append(f"- {t}: " + ", ".join(f"{k} [{', '.join(f'{x:.4f}' for x in w)}]" for k, w in v.items()) + "\n")
        if "b" in S:
            OUT.append("\n**filler layouts against the instruction-first prompt on MultiNLI (post hoc exact McNemar, Holm over all 12)**\n")
            show(pd.DataFrame(S["b"]).T.reset_index().rename(columns={"index": "model|format|layout"}), r=5)
        if "c" in S:
            OUT.append("\n**flip AUROC of the negated margin: intervals from unstratified (lo, hi) and task-stratified (lo_strat, "
                       "hi_strat) item resamples; auc_round5 = margins rounded to five decimals**\n")
            show(pd.DataFrame(S["c"]).T.reset_index().rename(columns={"index": "format|model"}), r=4)
        if "d" in S:
            d = S["d"]
            OUT.append(f"\n**free-form agreement per cell ({d['n_cells']} cells)**: below 90%: " + "; ".join(
                f"{x['model']} {x['fmt']} {x['task']} {x['cond']} {x['agree']:.1f}" for x in d["below90"]) +
                f". Lowest other cell: {d['min_other']['model']} {d['min_other']['fmt']} {d['min_other']['task']} "
                f"{d['min_other']['cond']} {d['min_other']['agree']:.1f}\n")
            OUT.append("\n**NF4 Qwen 2.5 in the instruction pool: effects significant within the 63 tests of an instruction, "
                       "and their p_Holm over all 630 tests of the format**\n")
            show(pd.DataFrame(d["qwen_nf4"])[["task", "cand", "cond", "acc_base", "delta", "b", "c", "p_holm63", "p_holm630"]], r=5)
        if "e" in S:
            OUT.append("\n**free-form answers that open with another letter than the constrained prediction**: top1_is_free = the "
                       "free-form letter is the most probable single first token; gap = log-probability distance of the other "
                       f"ones from the top token\n```\n{json.dumps(S['e'], indent=1)}\n```\n")
        if "f" in S:
            OUT.append("\n**base models: share (%) of pairs of a prompt and an answer letter for which each form is scored**\n")
            show(pd.DataFrame(S["f"]).T.reset_index().rename(columns={"index": "model|setting"}), r=3)
        if "g" in S:
            OUT.append("\n**agreement with the earlier RTX 3090 implementation (%, bare-letter predictions, discovery set)**\n")
            show(pd.DataFrame(S["g"]).T.reset_index().rename(columns={"index": "model|format|task"}), r=2)
    for k, w in (("r8gpu_opener_fp32.json", "32-bit arithmetic, smaller siblings with the same label forms"),
                 ("r8gpu_opener.json", "bfloat16, core instruction models; includes the rounding noise of another batch")):
        G = rd("checks/" + k)
        if G:
            OUT.append(f"\n**appended openers against each continuation as its own row of a padded batch ({w}; nats)**\n")
            for m, v in G.items():
                OUT.append(f"- {m}: {v['rows']} prompts, openers {v['openers']}, largest difference {v['max_abs_diff']:.2e}, median "
                           f"{v['median_abs_diff']:.2e}, same label {100 * v['argmax_agree']:.2f}%\n")


def checks_r9():
    h("Checks after internal review round 9")
    S = rd("checks/r9check.json")
    if S:
        if "a" in S:
            OUT.append("\n**mean absolute effect over the nine edits (pp), discovery items only and pooled; rms_corrected = root mean "
                       "square effect after subtracting the sampling variance of every effect**\n")
            R = pd.DataFrame(S["a"]); show(R, r=2)
            show(R.groupby(["items", "task"])[["mean_abs", "rms", "rms_corrected"]].agg(["min", "max"]).pipe(
                lambda x: x.set_axis([" ".join(c) for c in x.columns], axis=1)).reset_index(), r=2)
        if "b" in S:
            OUT.append("\n**flip AUROC within one model, format, and task (primary values of Section 4.5)**: ceiling_edit = edits ranked "
                       "by their observed flip rate in the same cell\n")
            R = pd.DataFrame(S["b"]); show(R, r=3)
            num = [c for c in R.columns if c not in ("model", "fmt", "task", "n", "flips")]
            show(R.groupby("task")[num].agg(["min", "max"]).pipe(lambda x: x.set_axis([" ".join(c) for c in x.columns], axis=1)).T.reset_index(), r=3)
            OUT.append("overall: " + ", ".join(f"{c} {R[c].min():.4f} to {R[c].max():.4f}" for c in num) +
                       f"; margin above the ceiling in {int((R.margin > R.ceiling_edit).sum())} of {len(R)} cells\n")
        if "c" in S:
            OUT.append("\n**black-box proxy: neg9 = the nine other pool instructions (primary), neg10 = with the shared instruction, "
                       "negm = negated margin on the same pairs; [AUROC, 95% bounds], unstratified item bootstrap, 10,000 resamples**\n")
            for f, v in S["c"].items():
                for k in ("neg9", "neg10", "negm"):
                    c = v[f"cells_{k}"]
                    OUT.append(f"- {f} {k}: pooled {', '.join(f'{x:.4f}' for x in v[f'pooled_{k}'])}; within tasks mnli {v[f'mnli_{k}']:.3f}, "
                               f"bbh {v[f'bbh_date_{k}']:.3f}, arc {v[f'arc_{k}']:.3f}; within one model and task {min(c.values()):.4f} to "
                               f"{max(c.values()):.4f} ({', '.join(f'{a} {b:.3f}' for a, b in c.items())})\n")
                for k in ("neg9", "neg10"):
                    OUT.append(f"- {f} {k}: full agreement {v[f'full_agree_share_{k}']:.1f}% of the items; flips {v[f'flip_full_{k}']:.1f}% there and "
                               f"{v[f'flip_rest_{k}']:.1f}% elsewhere\n")
        if "d" in S:
            OUT.append("\n**severity of lex_typo (means over all items; one character changes per changed word)**\n")
            show(pd.DataFrame(S["d"]).T.reset_index().rename(columns={"index": "task"}), r=2)
    A50 = rd("checks/free_extraction_sample50_audit.csv")
    if A50 is not None:
        OUT.append(f"\n**audit of 50 free-form answers (free_extraction_sample50_audit.csv)**: extracted label equals the stated answer in "
                   f"{int(A50.equal.sum())} of {len(A50)}\n")


def checks_r12():
    h("Checks after review round 12: the two smallest instruction-tuned ladder models added (17 models)")
    A = rd("checks/r12check_relation17.csv"); Z = rd("checks/r12check_relation17_streams.csv")
    I = rd("checks/r12check_interaction17.csv"); B = rd("checks/r12check_interaction17_baselines.csv")
    if A is not None:
        OUT.append("\n**relation of baseline accuracy and largest gain (Section 4.4) for four model sets; Holm over the three tasks of a "
                   "format; xfit = cross-fitted**\n")
        show(A[["models", "fmt", "task", "rho", "p_holm", "rho_logit", "p_logit_holm", "xfit", "p_xfit_holm", "xfit_logit",
                "p_xfit_logit_holm", "rho_family", "p_family_holm", "xfit_family", "p_xfit_family_holm"]], r=4)
    if Z is not None:
        OUT.append("\n**17 models, cross-fitted test over 20 random streams**\n")
        show(Z.groupby(["fmt", "task"])[["mean", "p_holm", "p_logit_holm"]].agg(["min", "max"]).pipe(
            lambda x: x.set_axis([" ".join(c) for c in x.columns], axis=1)).reset_index(), r=4)
    O = rd("checks/r12check_relation17_ties.csv")
    if O is not None:
        OUT.append("\n**cross-fitted test with the nine perturbations in 20 random orders (rule for ties on the selection half)**\n")
        show(O.groupby(["models", "fmt", "task"])[["mean", "p_holm", "p_logit_holm"]].agg(["min", "max"]).pipe(
            lambda x: x.set_axis([" ".join(c) for c in x.columns], axis=1)).reset_index(), r=4)
    if I is not None:
        OUT.append("\n**format interaction, 17 models: cells significant with Holm over the 27 cells of a model**\n")
        show(I[I.p_int_holm < .05], r=4)
        OUT.append(f"significant over all {len(I)} cells: {int((I.p_int_holm_all17 < .05).sum())}\n")
    if B is not None:
        OUT.append("\n**baselines of the two added models (NF4 - bfloat16)**\n")
        show(B[B.model.isin(["qwen25-1.5b-it", "qwen25-0.5b-it"])], r=4)
    D = rd("../old_outputs/dsem_encoders.csv")
    if D is not None:
        OUT.append("\n**semantic distance of the nine perturbations for the three encoders (lex_typo: mean over the first 30 items)**\n")
        show(D[D.pert.isin(["lex_rewrite", "lex_typo", "lex_lowercase", "struct_inst_first", "ctx_role", "ctx_irrelevant", "fmt_caps",
                            "fmt_separators", "instruction_rewrite"])].pivot_table(
            index=["encoder", "task"], columns="pert", values="d_sem").reset_index(), r=3)


def models():
    h("Models and revisions")
    M = rd("models_meta.json")
    if not M:
        return show(None)
    show(pd.DataFrame([dict(model=k, hf=v["hf"], rev=",".join(x[:10] for x in v["revisions"]),
                            params=(round(v["params"] / 1e9, 2) if v.get("params") else None), attn=",".join(v["attn"]),
                            dropped=";".join(v["dropped"]), openers="|".join(v["openers"]), runs=",".join(sorted(v["runs"])))
                       for k, v in M.items()]))


if __name__ == "__main__":
    OUT.append("# v3 fact sheet (generated by facts_v3.py; do not edit by hand)\n")
    for f in (models, s41, s42, s43, s44, s45, s46, s47, s48, s49, checks_r4, checks_r5, checks_r6, checks_r7, checks_r8, checks_r9, checks_r12):
        try:
            f()
        except Exception as e:      # a missing or partial input must not stop the other sections
            OUT.append(f"\n(section failed: {type(e).__name__}: {e})\n")
    open(os.path.join(A, "facts.md"), "w").write("".join(OUT))
    print("".join(OUT)[:3000])
