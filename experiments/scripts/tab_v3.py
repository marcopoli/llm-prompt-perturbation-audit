"""LaTeX tables of the v3 paper, written directly from the analysis outputs (no hand-copied numbers).
Writes analysis/tables/*.tex. Run locally with V3HOME pointing to the synced copy."""
import json, os
import numpy as np, pandas as pd

HOME = os.environ.get("V3HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
A = os.path.join(HOME, "analysis"); T = os.path.join(A, "tables"); os.makedirs(T, exist_ok=True)
DSEM = os.environ.get("DSEM", os.path.join(HOME, "old_outputs", "dsem_encoders.csv"))
PERT = ["lex_rewrite", "lex_typo", "lex_lowercase", "struct_inst_first", "ctx_role", "ctx_irrelevant",
        "fmt_caps", "fmt_separators", "instruction_rewrite"]
SHORT = {"llama31-8b-it": "Llama-8B-I", "gemma2-9b-it": "Gemma-9B-I", "qwen25-7b-it": "Qwen-7B-I",
         "llama31-8b-base": "Llama-8B", "gemma2-9b-base": "Gemma-9B", "qwen25-7b-base": "Qwen-7B"}
TASKN = {"mnli": "MNLI", "bbh_date": "BBH", "arc": "ARC"}
FMTN = {"bf16": "bfloat16", "nf4": "NF4"}


def tt(c):
    return "\\texttt{" + c.replace("_", "\\_") + "}"


def pfmt(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def _rnd(x, d=1):
    """Round half away from zero, as in the text (Python's own formatting rounds half to even). The value is first
    rounded to 9 decimals, so that binary noise (14.249999999999998 for 171/1200) does not decide the last digit."""
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(round(float(x), 9))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def sgn(x, d=1):
    """Signed number in math mode; one decimal (one item is 0.33 pp on MNLI and ARC, 0.4 pp on BBH)."""
    return f"${_rnd(x, d):+.{d}f}$".replace("-0.0$", "+0.0$")


def ci1(lo, hi):
    return f"$[{_rnd(lo):+.1f}, {_rnd(hi):+.1f}]$".replace("-0.0,", "+0.0,").replace("-0.0]", "+0.0]")


def cell_table(fmt):
    C = pd.read_csv(os.path.join(A, "cells.csv"))
    C = C[(C.rule == "any") & (C.set == "disc") & (C.family == f"confirm81_{fmt}_any")]
    if C.empty:
        return None
    R = pd.read_csv(os.path.join(A, "replication.csv")) if os.path.exists(os.path.join(A, "replication.csv")) else pd.DataFrame()
    D = pd.read_csv(DSEM) if os.path.exists(DSEM) else None
    rows = []
    for t in ["mnli", "bbh_date", "arc"]:
        for m in ["llama31-8b-it", "gemma2-9b-it", "qwen25-7b-it"]:
            for c in PERT:
                g = C[(C.task == t) & (C.model == m) & (C.cond == c)]
                if g.empty:
                    continue
                r = g.iloc[0]
                ds = D[(D.encoder == "minilm") & (D.task == t) & (D.pert == c)].d_sem.iloc[0] if D is not None else np.nan
                fr = r.flip / 100
                rep = "--"
                if r.p_holm < .05 and t in ("mnli", "arc") and len(R):
                    q = R[(R.family == f"confirm81_{fmt}_any") & (R.model == m) & (R.task == t) & (R.cond == c)]
                    if len(q):
                        rep = "yes" if bool(q.replicated.iloc[0]) else "no"
                nd = int(r.b + r.c)
                vals = [TASKN[t], SHORT[m], tt(c), sgn(r.delta), ci1(r.delta_lo_t, r.delta_hi_t), f"{fr:.3f}",
                        f"{abs(ds):.3f}", f"{nd}" + ("$^{\\dagger}$" if nd < 20 else ""), pfmt(r.p_holm), rep]
                if r.p_holm < .05:
                    vals = ["\\textbf{\\boldmath " + v + "}" for v in vals]
                rows.append(" & ".join(vals) + " \\\\")
    head = ("Task & Model & Perturbation & $\\Delta_{\\mathrm{acc}}$ & 95\\% CI & FR & $d_{\\mathrm{sem}}$ & "
            "$n_{\\mathrm{disc}}$ & $p_{\\mathrm{Holm}}$ & Rep. \\\\")
    lab = f"tab:cells_{fmt}"
    out = ["{\\scriptsize", "\\setlength{\\tabcolsep}{1.4pt}", "\\begin{longtable}{l l l r c r r r r c}",
           f"\\caption{{Instruction-tuned models, discovery set, {FMTN[fmt]}: all 81 tests of the primary family. "
           "$\\Delta_{\\mathrm{acc}}$ in percentage points, positive values are improvements; 95\\% CI: paired Tango "
           "score interval; FR: paired flip rate; $d_{\\mathrm{sem}}$: MiniLM semantic distance of the instruction; "
           "$p_{\\mathrm{Holm}}$: exact McNemar test, Holm-corrected over the 81 tests of this format; bold rows are "
           "significant; $^{\\dagger}$: fewer than 20 discordant pairs (underpowered). Rep.: whether the effect replicates on the new items (MNLI and ARC only); --: not tested (not significant on the discovery items, or BBH). The unadjusted equivalence counts of Section~\\ref{subsec4.2} correspond to a 90\\% interval inside $\\pm2$\\,pp.}"
           f"\\label{{{lab}}}\\\\", "\\toprule", head, "\\midrule", "\\endfirsthead",
           f"\\multicolumn{{10}}{{l}}{{\\emph{{Table~\\ref{{{lab}}} continued from previous page}}}}\\\\", "\\toprule", head,
           "\\midrule", "\\endhead", "\\midrule", "\\multicolumn{10}{r}{\\emph{continued on next page}}\\\\", "\\endfoot",
           "\\bottomrule", "\\endlastfoot"] + rows + ["\\end{longtable}", "}"]
    open(os.path.join(T, f"cells_{fmt}.tex"), "w").write("\n".join(out) + "\n")
    return len(rows)


def summary_table():
    C = pd.read_csv(os.path.join(A, "cells.csv"))
    R = pd.read_csv(os.path.join(A, "replication.csv")) if os.path.exists(os.path.join(A, "replication.csv")) else pd.DataFrame()
    lines = []
    for fmt in ("bf16", "nf4"):
        for rule in ("any", "bare"):
            F = C[C.family == f"confirm81_{fmt}_{rule}"]
            if F.empty:
                continue
            sig = F[F.p_holm < .05]
            rr = R[R.family == f"confirm81_{fmt}_{rule}"] if len(R) else pd.DataFrame()
            under = int(((F.b + F.c) < 20).sum()); eq0 = int((F.p_tost < .05).sum())
            E = C[C.eq_family == f"equiv_rep_{fmt}_{rule}"] if "eq_family" in C else pd.DataFrame()
            eqr = f"{int((E.p_tost_holm < .05).sum())}/{len(E)}" if len(E) else "--"
            lines.append(f"{FMTN[fmt]} & {'all forms' if rule == 'any' else 'bare'} & {len(F)} & {len(sig)} & "
                         f"{int((sig.delta > 0).sum())} & {int((sig.delta < 0).sum())} & "
                         f"{int(rr.replicated.sum()) if len(rr) else 0}/{len(rr)} & {eq0} & {eqr} & {under} \\\\")
    out = ["\\begin{table}[!htb]", "\\centering", "\\footnotesize\\setlength{\\tabcolsep}{4pt}",
           "\\caption{Summary of the primary family (81 exact McNemar tests per format on the discovery set, Holm-corrected "
           "within the format) and of the replication and equivalence tests. Scoring: all label forms (primary) or bare "
           "letters only. Sig.: Holm-significant tests, split into improvements (Impr.) and harms; Repl.: significant "
           "MultiNLI and ARC effects that replicate (same sign, Holm $p<0.05$ on the replication items); Eq.\\ disc.: cells "
           "equivalent to no effect within $\\pm2$\\,pp on the discovery set (unadjusted); Eq.\\ rep.: equivalent cells on "
           "the replication set (Holm over 54 tests); Underp.: tests with fewer than 20 discordant pairs.}\\label{tab:confirm}",
           "\\begin{tabular}{@{}llrrrrrrrr@{}}", "\\toprule",
           "Format & Scoring & Tests & Sig. & Impr. & Harm & Repl. & Eq.\\ disc. & Eq.\\ rep. & Underp. \\\\",
           "\\midrule"] + lines + ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(os.path.join(T, "confirm_summary.tex"), "w").write("\n".join(out) + "\n")


NAME = {"llama31-8b-it": "Llama 3.1 8B Instruct", "llama31-8b-base": "Llama 3.1 8B", "qwen25-7b-it": "Qwen 2.5 7B Instruct",
        "qwen25-7b-base": "Qwen 2.5 7B", "gemma2-9b-it": "Gemma 2 9B IT", "gemma2-9b-base": "Gemma 2 9B",
        "llama32-3b-it": "Llama 3.2 3B Instruct", "gemma2-2b-it": "Gemma 2 2B IT", "gemma2-2b-base": "Gemma 2 2B",
        "qwen25-0.5b-it": "Qwen 2.5 0.5B Instruct", "qwen25-0.5b-base": "Qwen 2.5 0.5B",
        "qwen25-1.5b-it": "Qwen 2.5 1.5B Instruct", "qwen25-1.5b-base": "Qwen 2.5 1.5B",
        "qwen25-3b-it": "Qwen 2.5 3B Instruct", "qwen25-3b-base": "Qwen 2.5 3B", "qwen25-14b-it": "Qwen 2.5 14B Instruct",
        "mistral-7b-it": "Mistral 7B Instruct v0.3", "olmo2-7b-it": "OLMo 2 7B Instruct",
        "olmo2-13b-it": "OLMo 2 13B Instruct", "phi35-mini-it": "Phi-3.5-mini Instruct",
        "falcon3-7b-it": "Falcon3 7B Instruct", "granite31-8b-it": "Granite 3.1 8B Instruct",
        "yi15-9b-it": "Yi-1.5 9B Chat", "smollm2-1.7b-it": "SmolLM2 1.7B Instruct",
        "llama31-8b-it-awq": "Llama 3.1 8B Instruct AWQ", "llama31-8b-it-gptq": "Llama 3.1 8B Instruct GPTQ"}


def models_table():
    """Model table from analysis/models_meta.json (repository, revision, parameters, runs)."""
    fn = os.path.join(A, "models_meta.json")
    if not os.path.exists(fn):
        return None
    M = json.load(open(fn))
    order = [k for k in NAME if k in M] + sorted(k for k in M if k not in NAME)
    out = [r"\begin{table}[!htb]", r"\centering", r"\scriptsize\setlength{\tabcolsep}{3pt}",
           r"\caption{Models, Hugging Face repositories, and revisions. Parameters are counted from the weight files. "
           r"The Llama~3.1 weights come from the \texttt{unsloth} mirror; their files are byte-identical to the Meta release "
           r"(equal SHA-256). Formats: runs in bfloat16 (B), NF4 (N), and further weight formats or compute types, "
           r"including partial quantization (F; Sections~\ref{subsec4.7} and~\ref{subsec4.9}). No parameter count is "
           r"given for the pre-quantized AWQ and GPTQ checkpoints, whose weights are packed.}\label{tab:models}",
           r"\begin{tabular}{@{}lr>{\raggedright\arraybackslash}p{0.42\textwidth}ll@{}}", r"\toprule",
           r"Model & Params & Repository & Revision & Runs \\", r"\midrule"]
    for k in order:
        r = M[k]
        fm = sorted({x["fmt"] for x in r["runs"].values()})
        runs = "".join(c for c, ok in (("B", "bf16" in fm), ("N", "nf4" in fm),
                                        ("F", any(f not in ("bf16", "nf4") for f in fm))) if ok)
        par = f"{r['params'] / 1e9:.2f}B" if r.get("params") else "--"
        rev = ",".join(x[:7] for x in r["revisions"])
        repo = r['hf'].replace('_', chr(92) + '_').replace('/', '/' + chr(92) + 'allowbreak ', 1)
        out.append(f"{NAME.get(k, k)} & {par} & \\texttt{{{repo}}} & "
                   f"\\texttt{{{rev}}} & {runs} \\\\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(T, "models.tex"), "w").write("\n".join(out) + "\n")
    return len(order)


def _longtable(lab, caption, head, ncol, spec, rows):
    return (["{\\scriptsize", "\\setlength{\\tabcolsep}{2pt}", f"\\begin{{longtable}}{{{spec}}}",
             f"\\caption{{{caption}}}\\label{{{lab}}}\\\\", "\\toprule", head, "\\midrule", "\\endfirsthead",
             f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{Table~\\ref{{{lab}}} continued from previous page}}}}\\\\", "\\toprule",
             head, "\\midrule", "\\endhead", "\\midrule", f"\\multicolumn{{{ncol}}}{{r}}{{\\emph{{continued on next page}}}}\\\\",
             "\\endfoot", "\\bottomrule", "\\endlastfoot"] + rows + ["\\end{longtable}", "}"])


def interaction_table():
    """Format x perturbation interaction (aggregated scoring): discovery (81) and replication (54) cells."""
    fn = os.path.join(A, "format_interaction.csv")
    if not os.path.exists(fn):
        return None
    I = pd.read_csv(fn); I = I[I.rule == "any"]
    rows = []
    for sset in ("disc", "rep"):
        for t in ["mnli", "bbh_date", "arc"]:
            for m in ["llama31-8b-it", "gemma2-9b-it", "qwen25-7b-it"]:
                for c in PERT:
                    g = I[(I.set == sset) & (I.task == t) & (I.model == m) & (I.cond == c)]
                    if g.empty:
                        continue
                    r = g.iloc[0]
                    vals = ["discovery" if sset == "disc" else "replication", TASKN[t], SHORT[m], tt(c), sgn(r.delta_nf4),
                            sgn(r.delta_bf16), sgn(r["diff"]), f"{int(r.n_nonzero)}", pfmt(r.p_holm)]
                    if r.p_holm < .05:
                        vals = ["\\textbf{\\boldmath " + v + "}" for v in vals]
                    rows.append(" & ".join(vals) + " \\\\")
    head = ("Set & Task & Model & Perturbation & $\\Delta^{\\mathrm{NF4}}$ & $\\Delta^{\\mathrm{bf16}}$ & Difference & "
            "$n_{\\neq 0}$ & $p_{\\mathrm{Holm}}$ \\\\")
    cap = ("Does a perturbation act differently in the two formats? $\\Delta$ in percentage points; Difference "
           "$=\\Delta^{\\mathrm{NF4}}-\\Delta^{\\mathrm{bf16}}$; $n_{\\neq 0}$: items whose change in correctness differs "
           "between the formats; $p_{\\mathrm{Holm}}$: sign-flip test, Holm-corrected over the cells of each set "
           "(81 discovery, 54 replication); bold rows are significant.")
    out = _longtable("tab:interaction", cap, head, 9, "l l l l r r r r r", rows)
    open(os.path.join(T, "interaction.tex"), "w").write("\n".join(out) + "\n")
    return len(rows)


def equivalence_table():
    """Equivalence within +-2 pp on the replication set (aggregated scoring), Holm per format."""
    C = pd.read_csv(os.path.join(A, "cells.csv"))
    if "eq_family" not in C:
        return None
    rows = []
    for fmt in ("bf16", "nf4"):
        E = C[C.eq_family == f"equiv_rep_{fmt}_any"]
        for t in ["mnli", "arc"]:
            for m in ["llama31-8b-it", "gemma2-9b-it", "qwen25-7b-it"]:
                for c in PERT:
                    g = E[(E.task == t) & (E.model == m) & (E.cond == c)]
                    if g.empty:
                        continue
                    r = g.iloc[0]
                    vals = [FMTN[fmt], TASKN[t], SHORT[m], tt(c), sgn(r.delta), ci1(r.delta_lo_t, r.delta_hi_t),
                            f"{int(r.b + r.c)}", pfmt(r.p_tost_holm), "yes" if r.p_tost_holm < .05 else "no"]
                    if r.p_tost_holm < .05:
                        vals = ["\\textbf{\\boldmath " + v + "}" for v in vals]
                    rows.append(" & ".join(vals) + " \\\\")
    head = ("Format & Task & Model & Perturbation & $\\Delta_{\\mathrm{acc}}$ & 95\\% CI & $n_{\\mathrm{disc}}$ & "
            "$p_{\\mathrm{TOST}}$ & Equiv. \\\\")
    cap = ("Equivalence to no effect within $\\pm2$\\,pp on the replication items (1{,}200 MNLI, 872 ARC). "
           "$p_{\\mathrm{TOST}}$: larger one-sided Tango score test $p$-value, Holm-corrected over the 54 tests of each "
           "format; bold rows are equivalent. The 95\\% intervals are not corrected for multiple testing, so an interval "
           "inside $\\pm2$\\,pp does not imply equivalence after Holm correction.")
    out = _longtable("tab:equivalence", cap, head, 9, "l l l l r c r r c", rows)
    open(os.path.join(T, "equivalence.tex"), "w").write("\n".join(out) + "\n")
    return len(rows)


BASEN = {"llama31-8b-base": "Llama 3.1 8B", "gemma2-9b-base": "Gemma 2 9B", "qwen25-7b-base": "Qwen 2.5 7B"}


def base_fit_table():
    """Base models with and without the answer cue (discovery set): fit and sensitivity per task (an_v3_rel base_cue)."""
    fn = os.path.join(A, "rel_summary.json")
    if not os.path.exists(fn):
        return None
    R = json.load(open(fn)).get("base_cue", {})
    rows = []
    for m in BASEN:
        for fmt in ("bf16", "nf4"):
            for cue in ("", "_cue"):
                v = R.get(f"{m}_{fmt}{cue}")
                if not v:
                    continue
                cells = []
                for t in ("mnli", "bbh_date", "arc"):
                    x = v["tasks"][t]
                    cells += [f"{_rnd(x['acc_base']):.1f}", f"{_rnd(x['top_share'], 0):.0f}", f"{x['mass_base']:.2f}"]
                rows.append(" & ".join([BASEN[m], FMTN[fmt], "yes" if cue else "no"] + cells
                                       + [f"{_rnd(v['mean_flip']):.1f}", f"{v['n_sig']} ({v['n_improve']})"]) + " \\\\")
    if not rows:
        return None
    out = ["\\begin{table}[!htbp]", "\\centering", "\\scriptsize\\setlength{\\tabcolsep}{2.5pt}",
           "\\caption{Base models on the discovery set without and with the answer cue. Acc: baseline accuracy (\\%); "
           "Top: share of the most frequent predicted label under the baseline prompt (\\%); Mass: median label mass under "
           "the baseline prompt; FR: paired flip rate averaged over the 27 tests (\\%); Sig.: tests with Holm-corrected "
           "$p<0.05$ among the 27 tests of one model, format, and cue setting, with the number of improvements in "
           "parentheses.}\\label{tab:base_fit}",
           "\\begin{tabular}{@{}lllrrrrrrrrrrr@{}}", "\\toprule",
           " & & & \\multicolumn{3}{c}{MNLI} & \\multicolumn{3}{c}{BBH} & \\multicolumn{3}{c}{ARC} & & \\\\",
           "\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\\cmidrule(lr){10-12}",
           "Model & Format & Cue & Acc & Top & Mass & Acc & Top & Mass & Acc & Top & Mass & FR & Sig. \\\\", "\\midrule"]
    out += rows + ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(os.path.join(T, "base_fit.tex"), "w").write("\n".join(out) + "\n")
    return len(rows)


def base_sig_table():
    """All significant base-model effects (Holm over 27 tests per model, format, and cue setting)."""
    fn = os.path.join(A, "base_cue_cells.csv")
    if not os.path.exists(fn):
        return None
    D = pd.read_csv(fn)
    D = D[D.p_holm < .05].copy()
    D["mo"] = D.model.map({m: i for i, m in enumerate(BASEN)}); D["to"] = D.task.map({"mnli": 0, "bbh_date": 1, "arc": 2})
    D = D.sort_values(["mo", "fmt", "cue", "to", "delta"])
    rows = [" & ".join([BASEN[r.model], FMTN[r.fmt], "yes" if r.cue else "no", TASKN[r.task], tt(r.cond),
                        f"{_rnd(r.acc_base):.1f}", sgn(r.delta), f"{_rnd(r.flip):.1f}", pfmt(r.p_holm)]) + " \\\\"
            for r in D.itertuples()]
    head = ("Model & Format & Cue & Task & Perturbation & Acc & $\\Delta_{\\mathrm{acc}}$ & FR & $p_{\\mathrm{Holm}}$ \\\\")
    cap = ("Base models: all effects with Holm-corrected $p<0.05$ on the discovery set (exact McNemar test, Holm over the 27 "
           "tests of one model, format, and cue setting). Acc: baseline accuracy (\\%); $\\Delta_{\\mathrm{acc}}$ in "
           "percentage points; FR: paired flip rate (\\%).")
    out = _longtable("tab:base_sig", cap, head, 9, "@{}lllllrrrr@{}", rows)
    open(os.path.join(T, "base_sig.tex"), "w").write("\n".join(out) + "\n")
    return len(rows)


REL15_ORDER = ["llama31-8b-it", "gemma2-9b-it", "qwen25-7b-it", "llama32-3b-it", "gemma2-2b-it", "qwen25-3b-it",
               "qwen25-14b-it", "mistral-7b-it", "olmo2-7b-it", "olmo2-13b-it", "phi35-mini-it", "falcon3-7b-it",
               "granite31-8b-it", "yi15-9b-it", "smollm2-1.7b-it"]


SHORT15 = {"llama31-8b-it": "Llama 3.1 8B", "gemma2-9b-it": "Gemma 2 9B", "qwen25-7b-it": "Qwen 2.5 7B",
           "llama32-3b-it": "Llama 3.2 3B", "gemma2-2b-it": "Gemma 2 2B", "qwen25-3b-it": "Qwen 2.5 3B",
           "qwen25-14b-it": "Qwen 2.5 14B", "mistral-7b-it": "Mistral 7B v0.3", "olmo2-7b-it": "OLMo 2 7B",
           "olmo2-13b-it": "OLMo 2 13B", "phi35-mini-it": "Phi-3.5-mini", "falcon3-7b-it": "Falcon3 7B",
           "granite31-8b-it": "Granite 3.1 8B", "yi15-9b-it": "Yi-1.5 9B", "smollm2-1.7b-it": "SmolLM2 1.7B"}


def fit15_table():
    """Baseline accuracy and largest gain of the 15 instruction-tuned models on the discovery set, with the relation
    statistics of an_v3_rel part A (Section 4.4). Accuracy and gain come from baseline_fit.csv and cells.csv and are
    checked against the points stored in rel_summary.json."""
    fr, fb, fc = (os.path.join(A, f) for f in ("rel_summary.json", "baseline_fit.csv", "cells.csv"))
    if not all(os.path.exists(f) for f in (fr, fb, fc)):
        return None
    R = json.load(open(fr)).get("relation15", {})
    RF = json.load(open(fr)).get("relation15_family", {})    # family-level check (ten family means)
    cols = [(f, t) for f in ("bf16", "nf4") for t in ("mnli", "bbh_date", "arc")]
    if not all(f"{f}_{t}" in R and f"{f}_{t}" in RF for f, t in cols):
        return None
    B = pd.read_csv(fb); B = B[B.set == "disc"].set_index(["model", "fmt", "task"])
    C = pd.read_csv(fc)
    G = C[(C.set == "disc") & (C.rule == "any") & C.cond.isin(PERT)].groupby(["model", "fmt", "task"]).delta.max()
    dag = "$^\\dagger$"
    p3 = lambda p: "$<$0.001" if p < 0.001 else f"{_rnd(p, 3):.3f}"
    r2 = lambda r: f"${_rnd(r, 2):.2f}$"
    rows = []
    for i, m in enumerate(REL15_ORDER):
        cells = []
        for f, t in cols:
            acc, gmax, mass = B.at[(m, f, t), "acc_base"], G[(m, f, t)], B.at[(m, f, t), "mass_any"]
            pt = {p["model"]: p for p in R[f"{f}_{t}"]["points"]}[m]
            assert abs(acc - pt["acc"]) < 0.006 and abs(gmax - pt["max_gain"]) < 0.006, (m, f, t, acc, gmax, pt)
            cells.append(f"{_rnd(acc):.1f}\\,({sgn(gmax)}){dag if mass < 0.5 else ''}")
        rows.append(" & ".join([SHORT15[m]] + cells) + " \\\\" + (" \\midrule" if i == 2 else ""))
    V = [R[f"{f}_{t}"] for f, t in cols]
    VF = [RF[f"{f}_{t}"] for f, t in cols]
    assert all(abs(v["rho_family_means"] - w["rho_family"]) < 1e-9 for v, w in zip(V, VF))
    xh, xlh = [], []      # cross-fitted permutation p-values, Holm-corrected over the three tasks of a format
    for f in ("bf16", "nf4"):
        xh += list(_holm([R[f"{f}_{t}"]["x10k_perm_p"] for t in ("mnli", "bbh_date", "arc")]))
        xlh += list(_holm([R[f"{f}_{t}"]["x10k_logit_perm_p"] for t in ("mnli", "bbh_date", "arc")]))
    stats = [("In-sample $\\rho$", [r2(v["rho"]) for v in V]),
             ("\\quad $p_{\\mathrm{Holm}}$", [p3(v["perm_p_holm"]) for v in V]),
             ("Cross-fitted $\\rho$", [r2(v["x10k_mean"]) for v in V]),
             ("\\quad 2.5\\% of splits", [r2(v["x10k_q025"]) for v in V]),
             ("\\quad 97.5\\% of splits", [r2(v["x10k_q975"]) for v in V]),
             ("\\quad $p_{\\mathrm{Holm}}$", [p3(x) for x in xh]),
             ("Family means: $\\rho$", [r2(w["rho_family"]) for w in VF]),
             ("\\quad $p_{\\mathrm{Holm}}$", [p3(w["perm_p_family_holm"]) for w in VF]),
             ("\\quad cross-fitted $\\rho$", [r2(w["x10k_family_mean"]) for w in VF]),
             ("\\quad cross-fitted $p_{\\mathrm{Holm}}$", [p3(w["x10k_family_perm_p_holm"]) for w in VF]),
             ("Logit scale: $\\rho$", [r2(v["rho_logit"]) for v in V]),
             ("\\quad $p_{\\mathrm{Holm}}$", [p3(v["perm_p_logit_holm"]) for v in V]),
             ("\\quad cross-fitted $\\rho$", [r2(v["x10k_logit_mean"]) for v in V]),
             ("\\quad cross-fitted $p_{\\mathrm{Holm}}$", [p3(x) for x in xlh])]
    out = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize\setlength{\tabcolsep}{2pt}",
           r"\caption{Baseline accuracy (\%) of the 15 instruction-tuned models on the discovery items and, in "
           r"parentheses, the largest accuracy change over the nine perturbations ($\Delta_{\max}$, pp). The first three "
           r"rows are the core instruction models; all models are the instruction-tuned versions (Table~\ref{tab:models}). $^\dagger$: median label mass under the baseline prompt below 0.5. "
           r"Lower rows: Spearman $\rho$ between baseline accuracy and $\Delta_{\max}$ over the 15 models with its "
           r"permutation $p$-value, Holm-corrected over the three tasks of a format; the mean cross-fitted $\rho$, its "
           r"2.5\% and 97.5\% quantiles over the splits, and its permutation $p$-value, Holm-corrected in the same way; "
           r"the same in-sample and cross-fitted $\rho$ for the means of the ten families, with permutation $p$-values "
           r"over the families; and the same in-sample and cross-fitted statistics for the gain "
           r"on the logit scale (Section~\ref{subsec3.5}).}\label{tab:fit15}",
           r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{2.5cm}rrrrrr@{}}", r"\toprule",
           r" & \multicolumn{3}{c}{bfloat16} & \multicolumn{3}{c}{NF4} \\",
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
           r"Model & MNLI & BBH & ARC & MNLI & BBH & ARC \\", r"\midrule"]
    out += rows + [r"\midrule"] + [" & ".join([lab] + v) + " \\\\" for lab, v in stats]
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(T, "fit15.tex"), "w").write("\n".join(out) + "\n")
    return len(rows)


POS_COLS = [(m, f) for m in ("llama31-8b-it", "gemma2-9b-it", "qwen25-7b-it") for f in ("bf16", "nf4")]


def pos_table():
    """Instruction position (E7, Section 4.8): accuracies, label mass under the end mask, and paired differences of
    the position and mask conditions for the three core instruction models on the discovery items, from
    pos_summary.json. Bold: Holm-corrected p < 0.05 within the 33 E7 tests of a model and format."""
    fn = os.path.join(A, "pos_summary.json")
    if not os.path.exists(fn):
        return None
    E = {(r["model"], r["fmt"], r["task"]): r for r in json.load(open(fn)).get("e7", [])}
    if not all((m, f, t) in E for m, f in POS_COLS for t in ("mnli", "bbh_date", "arc")):
        return None
    ac = lambda x: f"{_rnd(x):.1f}"

    def dv(x):
        s = sgn(x["delta"])
        return "\\textbf{\\boldmath " + s + "}" if x["p_holm"] < .05 else s

    def row(lab, t, fn_):
        return " & ".join([lab] + [fn_(E[(m, f, t)]) for m, f in POS_COLS]) + " \\\\"
    head = {"mnli": "MultiNLI (300 items)", "bbh_date": "BBH (250 items)", "arc": "ARC (300 items)"}
    rows = []
    for t in ("mnli", "bbh_date", "arc"):
        rows.append(("\\midrule " if t != "mnli" else "") + f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{head[t]}}}}} \\\\")
        rows += [row("Accuracy, instruction last", t, lambda r: ac(r["acc"]["att_last"])),
                 row("Accuracy, instruction first", t, lambda r: ac(r["acc"]["att_first"])),
                 row("First $-$ last, $k=0$", t, lambda r: dv(r["first_gain_k"]["0"]))]
        rows += [row(f"\\quad $k={k}$", t, lambda r, k=k: dv(r["first_gain_k"][str(k)])) for k in (4, 16, 48)]
        rows += [row("Instruction repeated $-$ last", t, lambda r: dv(r["sandwich_vs_last"])),
                 row("Body mask $-$ first", t, lambda r: dv(r["mbody_vs_first"])),
                 row("End mask $-$ first", t, lambda r: dv(r["mtail_vs_first"])),
                 row("\\quad label mass, end mask", t, lambda r: f"{_rnd(r['mass_median']['att_first_mtail'], 3):.3f}")]
        if t == "mnli":
            for lay, nm in (("mid", "Mid"), ("pre", "Pre")):
                rows += [row(f"{nm} layout: accuracy", t, lambda r, lay=lay: ac(r["acc"][f"ctl_{lay}_none"])),
                         row("\\quad instruction mask", t, lambda r, lay=lay: dv(r[f"ctl_{lay}"]["mbody"])),
                         row("\\quad filler mask", t, lambda r, lay=lay: dv(r[f"ctl_{lay}"]["mfill"]))]
            for q in range(4):
                rows += [row(f"Quarter {q + 1}: instruction mask", t, lambda r, q=q: dv(r["ranges"][str(q)]["mbody"])),
                         row("\\quad filler mask", t, lambda r, q=q: dv(r["ranges"][str(q)]["mfill"]))]
    cap = (r"Instruction position for the three core instruction models on the discovery items "
           r"(Section~\ref{subsec4.8}; constructions in \ref{secA4}). Accuracies in \%, label mass as the median "
           r"over the items, all other values are paired accuracy differences in pp. First $-$ last: instruction before "
           r"the body minus instruction after the body, with $k$ lines of hyphens between them ($k=0$ compares the "
           r"prompts of \texttt{struct\_inst\_first} and the baseline). Instruction repeated: instruction before and "
           r"after the body. Body mask and end mask: instruction first, and the body tokens, or the tokens after the "
           r"body, cannot attend to the instruction. Mid and pre layout (MultiNLI only): instruction / filler / body and "
           r"filler / instruction / body; the masks stop the body tokens from attending to the instruction or to the filler, "
           r"which has the same number of tokens, and the differences are taken against the same layout without a "
           r"mask. Quarters: the mid-layout masks in one quarter of the decoder layers only, from the first (Quarter~1) "
           r"to the last. Bold: $p_{\mathrm{Holm}}<0.05$ (exact McNemar test, Holm over the 33 tests of a model and "
           r"format).")
    head = [r" & \multicolumn{2}{c}{Llama 3.1 8B} & \multicolumn{2}{c}{Gemma 2 9B} & \multicolumn{2}{c}{Qwen 2.5 7B} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
            r" & bfloat16 & NF4 & bfloat16 & NF4 & bfloat16 & NF4 \\"]
    # longtable: the table is taller than one page (as a float it ran past the page by 124 pt)
    out = [r"{\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\begin{longtable}{@{}lrrrrrr@{}}",
           f"\\caption{{{cap}}}\\label{{tab:pos}}\\\\", r"\toprule"] + head + [r"\midrule", r"\endfirsthead",
           r"\multicolumn{7}{@{}l}{\emph{Table~\ref{tab:pos} continued from previous page}}\\", r"\toprule"] + head + [
           r"\midrule", r"\endhead", r"\midrule", r"\multicolumn{7}{r@{}}{\emph{continued on next page}}\\", r"\endfoot",
           r"\bottomrule", r"\endlastfoot"]
    out += rows + [r"\end{longtable}", r"}"]
    open(os.path.join(T, "pos.tex"), "w").write("\n".join(out) + "\n")
    return len(rows)


TASKHEAD = {"mnli": "MultiNLI (300 items)", "bbh_date": "BBH (250 items)", "arc": "ARC (300 items)"}
HEAD6 = [r" & \multicolumn{2}{c}{Llama 3.1 8B} & \multicolumn{2}{c}{Gemma 2 9B} & \multicolumn{2}{c}{Qwen 2.5 7B} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r" & bfloat16 & NF4 & bfloat16 & NF4 & bfloat16 & NF4 \\"]
CTL_ROWS = {"mnli": ["ctx_role", "role_first", "sys_role", "lex_typo", "typo_nl", "typo_qsame", "struct_inst_first",
                     "struct_inst_repeat", "instruction_rewrite", "instruction_rewrite2"],
            "bbh_date": ["ctx_role", "role_first", "sys_role", "match_role", "match_first", "lex_typo",
                         "struct_inst_first", "struct_inst_repeat", "instruction_rewrite", "instruction_rewrite2"]}
CTL_ROWS["arc"] = CTL_ROWS["bbh_date"]


def bold_if(s, sig):
    return "\\textbf{\\boldmath " + s + "}" if sig else s


def controls_table():
    """Secondary prompt conditions of the three core instruction models on the discovery items (controls.csv of
    an_v3_items): paired accuracy differences against the baseline; Holm over all control tests of a model and format
    (30 tests for Llama 3.1 and Qwen 2.5, 27 for Gemma 2, which has no system role)."""
    fn = os.path.join(A, "controls.csv")
    if not os.path.exists(fn):
        return None
    C0 = pd.read_csv(fn)
    nfam = C0.groupby(["model", "fmt"]).size()
    if not all((m, f) in nfam.index for m, f in POS_COLS):
        return None
    assert all(nfam[(m, f)] == (27 if m == "gemma2-9b-it" else 30) for m, f in POS_COLS), nfam
    C = C0.set_index(["model", "fmt", "task", "cond"])
    rows = []
    for t in ("mnli", "bbh_date", "arc"):
        rows.append(("\\midrule " if t != "mnli" else "") + f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{TASKHEAD[t]}}}}} \\\\")
        acc = [C.loc[(m, f, t, "lex_typo"), "acc_ref"] for m, f in POS_COLS]
        rows.append(" & ".join(["Baseline accuracy"] + [f"{_rnd(a):.1f}" for a in acc]) + " \\\\")
        for c in CTL_ROWS[t]:
            cells = []
            for m, f in POS_COLS:
                if (m, f, t, c) in C.index:
                    x = C.loc[(m, f, t, c)]
                    cells.append(bold_if(sgn(x["delta"]), x["p_holm_model"] < .05))
                else:
                    cells.append("--")
            rows.append(" & ".join([tt(c)] + cells) + " \\\\")
    cap = (r"Secondary prompt conditions of the three core instruction models on the discovery items "
           r"(Section~\ref{subsec4.9}; prompts in \ref{secA4}). Baseline accuracy in \%, all other values are paired "
           r"accuracy changes against the baseline in pp. The rows \texttt{ctx\_role}, \texttt{lex\_typo}, "
           r"\texttt{struct\_inst\_first}, and \texttt{instruction\_rewrite} repeat primary conditions for comparison. "
           r"--: not run (Gemma~2 has no system role; task-matched role sentences only for BBH and ARC; typo "
           r"decomposition only for MultiNLI). Bold: $p_{\mathrm{Holm}}<0.05$ (exact McNemar test, Holm over all tests "
           r"of this table for a model and format: 30 for Llama~3.1 and Qwen~2.5, 27 for Gemma~2); the bold marks of "
           r"the repeated primary conditions therefore refer to this family.")
    out = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize\setlength{\tabcolsep}{3pt}",
           f"\\caption{{{cap}}}\\label{{tab:controls}}", r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule"]
    out += HEAD6 + [r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(T, "controls.tex"), "w").write("\n".join(out) + "\n")
    return len(rows)


SEED_MODELS = ["llama31-8b-it", "gemma2-9b-it", "qwen25-7b-it", "llama31-8b-base", "gemma2-9b-base", "qwen25-7b-base"]
SEEDN = {"llama31-8b-it": "Llama 3.1 8B IT", "gemma2-9b-it": "Gemma 2 9B IT", "qwen25-7b-it": "Qwen 2.5 7B IT",
         "llama31-8b-base": "Llama 3.1 8B", "gemma2-9b-base": "Gemma 2 9B", "qwen25-7b-base": "Qwen 2.5 7B"}


def seeds_table():
    """Typo seeds (items_summary.json typo_seeds of an_v3_items): the paired effect of lex_typo under the main seed
    (42) and the four further seeds (1 to 4), with the standard deviation over the five, for the six core models on
    the discovery items."""
    fn = os.path.join(A, "items_summary.json")
    if not os.path.exists(fn):
        return None
    S = {(r["model"], r["fmt"], r["task"]): r for r in json.load(open(fn)).get("typo_seeds", [])}
    if not all((m, f, t) in S for m in SEED_MODELS for f in ("bf16", "nf4") for t in ("mnli", "bbh_date", "arc")):
        return None
    rows = []
    for i, m in enumerate(SEED_MODELS):
        for f in ("bf16", "nf4"):
            for t in ("mnli", "bbh_date", "arc"):
                v = S[(m, f, t)]["deltas"]; sd = S[(m, f, t)]["sd"]
                assert len(v) == 5 and abs(round(sd, 3) * 1000 % 100 - 50) > 1e-6, (m, f, t, sd)
                rows.append(" & ".join([SEEDN[m] if f == "bf16" and t == "mnli" else "",
                                        FMTN[f] if t == "mnli" else "", TASKN[t]] + [sgn(x) for x in v]
                                       + [f"{_rnd(sd):.1f}"]) + " \\\\")
        if i < len(SEED_MODELS) - 1:
            rows[-1] += " \\midrule"
    cap = (r"Typo seeds: paired accuracy change (pp) of \texttt{lex\_typo} under the main seed (42) and four further "
           r"seeds, and the standard deviation over the five, for the six core models on the discovery items "
           r"(Section~\ref{subsec4.9}); IT: instruction-tuned.")
    out = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize\setlength{\tabcolsep}{4pt}",
           f"\\caption{{{cap}}}\\label{{tab:seeds}}", r"\begin{tabular}{@{}lllrrrrrr@{}}", r"\toprule",
           r"Model & Format & Task & Seed 42 & Seed 1 & Seed 2 & Seed 3 & Seed 4 & SD \\", r"\midrule"]
    out += rows + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(T, "seeds.tex"), "w").write("\n".join(out) + "\n")
    return len(rows)


def nosys_table():
    """Prompts with and without the default system block (nosys_tests.csv and rel_summary.json nosys_base of
    an_v3_rel): effects of the nine perturbations in each setting, and the paired change of the baseline itself."""
    fn, fr = os.path.join(A, "nosys_tests.csv"), os.path.join(A, "rel_summary.json")
    if not (os.path.exists(fn) and os.path.exists(fr)):
        return None
    N = pd.read_csv(fn).set_index(["model", "fmt", "system", "task", "cond"])
    Bs = {(r["model"], r["fmt"], r["task"]): r for r in json.load(open(fr)).get("nosys_base", [])}
    cols = [(m, f, s) for m in ("llama31-8b-it", "qwen25-7b-it") for f in ("bf16", "nf4") for s in ("default", "removed")]
    if not all((m, f, s, "mnli", "lex_typo") in N.index for m, f, s in cols) or len(Bs) != 12:
        return None
    dag = "$^\\dagger$"
    rows = []
    for t in ("mnli", "bbh_date", "arc"):
        rows.append(("\\midrule " if t != "mnli" else "") + f"\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{{TASKHEAD[t]}}}}} \\\\")
        rows.append(" & ".join(["Baseline accuracy"] + [f"{_rnd(N.loc[(m, f, s, t, 'lex_typo'), 'acc_base']):.1f}"
                                                          for m, f, s in cols]) + " \\\\")
        cells = []
        for m, f, s in cols:
            if s == "default":
                cells.append("")
            else:
                b = Bs[(m, f, t)]
                cells.append(bold_if(sgn(b["delta"]), b["p_holm"] < .05))
        rows.append(" & ".join(["\\quad change of the baseline"] + cells) + " \\\\")
        for c in PERT:
            cells = []
            for m, f, s in cols:
                x = N.loc[(m, f, s, t, c)]
                cells.append(bold_if(sgn(x["delta"]), x["p_holm"] < .05) + (dag if x["mass_cond"] < .5 else ""))
            rows.append(" & ".join([tt(c)] + cells) + " \\\\")
    cap = (r"Prompts with the default system block of the chat template (D) and without it (R) for the instruction "
           r"models of Llama~3.1 (knowledge-cutoff and date header) and Qwen~2.5 (identity message) on the discovery "
           r"items (Section~\ref{subsec4.9}). Baseline accuracy in \%; change of the baseline: R minus D for the "
           r"baseline prompt (pp; exact McNemar test, Holm over the three tasks of a model and format); all other "
           r"values are paired accuracy changes (pp) of the nine perturbations against the baseline of the same "
           r"setting. Bold: $p_{\mathrm{Holm}}<0.05$ (perturbations: Holm over the 27 tests of a model, format, and "
           r"setting; this family is smaller than the 81 tests of the primary family, so the ARC typo harm of NF4 "
           r"Llama~3.1 with the block is marked here but not in Table~\ref{tab:cells_nf4}). $^\dagger$: median label "
           r"mass of the perturbed condition below 0.5.")
    out = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize\setlength{\tabcolsep}{2.5pt}",
           f"\\caption{{{cap}}}\\label{{tab:nosys}}", r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
           r" & \multicolumn{4}{c}{Llama 3.1 8B Instruct} & \multicolumn{4}{c}{Qwen 2.5 7B Instruct} \\",
           r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
           r" & \multicolumn{2}{c}{bfloat16} & \multicolumn{2}{c}{NF4} & \multicolumn{2}{c}{bfloat16} & \multicolumn{2}{c}{NF4} \\",
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
           r" & D & R & D & R & D & R & D & R \\", r"\midrule"]
    out += rows + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(T, "nosys.tex"), "w").write("\n".join(out) + "\n")
    return len(rows)


def calib_table():
    """Content-free calibration (items_summary.json calibration of an_v3_items): baseline accuracy and mean absolute
    effect over the nine perturbations, without and with calibration, for the six core models (discovery set)."""
    fn = os.path.join(A, "items_summary.json")
    if not os.path.exists(fn):
        return None
    K = {(r["model"], r["fmt"], r["task"]): r for r in json.load(open(fn)).get("calibration", [])}
    if not all((m, f, t) in K for m in SEED_MODELS for f in ("bf16", "nf4") for t in ("mnli", "bbh_date", "arc")):
        return None
    rows = []
    for i, m in enumerate(SEED_MODELS):
        for f in ("bf16", "nf4"):
            cells = []
            for t in ("mnli", "bbh_date", "arc"):
                k = K[(m, f, t)]
                cells += [f"{_rnd(k['acc_base']):.1f}", f"{_rnd(k['acc_base_cal']):.1f}",
                          f"{k['mean_abs_delta']:.2f}", f"{k['mean_abs_delta_cal']:.2f}"]
            rows.append(" & ".join([NAME[m], FMTN[f]] + cells) + " \\\\" + (" \\midrule" if i == 2 and f == "nf4" else ""))
    cap = (r"Content-free calibration for the six core models on the discovery items (Section~\ref{subsec4.9}). "
           r"Acc: baseline accuracy (\%) without (raw) and with calibration (cal.); $|\Delta|$: mean absolute paired "
           r"accuracy change over the nine perturbations (pp), without and with calibration. The calibrated score of a "
           r"label is its log probability under the prompt minus its log probability under the content-free version of "
           r"the same prompt.")
    out = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize\setlength{\tabcolsep}{2pt}",
           f"\\caption{{{cap}}}\\label{{tab:calib}}", r"\begin{tabular}{@{}llrrrrrrrrrrrr@{}}", r"\toprule",
           r" & & \multicolumn{4}{c}{MNLI} & \multicolumn{4}{c}{BBH} & \multicolumn{4}{c}{ARC} \\",
           r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}\cmidrule(lr){11-14}",
           r" & & \multicolumn{2}{c}{Acc} & \multicolumn{2}{c}{$|\Delta|$} & \multicolumn{2}{c}{Acc} & \multicolumn{2}{c}{$|\Delta|$} & \multicolumn{2}{c}{Acc} & \multicolumn{2}{c}{$|\Delta|$} \\",
           r"Model & Format & raw & cal. & raw & cal. & raw & cal. & raw & cal. & raw & cal. & raw & cal. \\", r"\midrule"]
    out += rows + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(T, "calib.tex"), "w").write("\n".join(out) + "\n")
    return len(rows)


LADDER = ["qwen25-0.5b-it", "qwen25-1.5b-it", "qwen25-3b-it", "qwen25-7b-it", "qwen25-14b-it",
          "qwen25-0.5b-base", "qwen25-1.5b-base", "qwen25-3b-base", "qwen25-7b-base"]


def ladder_table():
    """Qwen 2.5 scale ladder (rel_summary.json ladder of an_v3_rel), discovery set: baseline accuracy and median label
    mass per task, mean flip rate, and the number of Holm-significant tests among the 27 of a model and format."""
    fn = os.path.join(A, "rel_summary.json")
    if not os.path.exists(fn):
        return None
    R = json.load(open(fn)).get("ladder", {})
    if not all(f"{m}_{f}" in R for m in LADDER for f in ("bf16", "nf4")):
        return None
    rows = []
    for i, m in enumerate(LADDER):
        for f in ("bf16", "nf4"):
            v = R[f"{m}_{f}"]
            cells = [f"{_rnd(v['tasks'][t]['acc_base']):.1f}" for t in ("mnli", "bbh_date", "arc")]
            cells += [f"{v['tasks'][t]['mass_base']:.2f}" for t in ("mnli", "bbh_date", "arc")]
            cells += [f"{_rnd(v['mean_flip']):.1f}", f"{v['n_sig']} ({v['n_improve']})"]
            rows.append(" & ".join([NAME[m], FMTN[f]] + cells) + " \\\\" + (" \\midrule" if i == 4 and f == "nf4" else ""))
    cap = (r"Qwen~2.5 scale ladder on the discovery items (Section~\ref{subsec4.9}). Acc: baseline accuracy (\%); "
           r"Mass: median label mass under the baseline prompt; FR: paired flip rate averaged over the 27 tests (\%); "
           r"Sig.: tests with $p_{\mathrm{Holm}}<0.05$ among the 27 tests of a model and format (exact McNemar test), "
           r"with the number of improvements in parentheses. The 7B models are the core models.")
    out = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize\setlength{\tabcolsep}{3pt}",
           f"\\caption{{{cap}}}\\label{{tab:ladder}}", r"\begin{tabular}{@{}llrrrrrrrr@{}}", r"\toprule",
           r" & & \multicolumn{3}{c}{Acc} & \multicolumn{3}{c}{Mass} & & \\",
           r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
           r"Model & Format & MNLI & BBH & ARC & MNLI & BBH & ARC & FR & Sig. \\", r"\midrule"]
    out += rows + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(T, "ladder.tex"), "w").write("\n".join(out) + "\n")
    return len(rows)


FMT_PANEL = {"llama31-8b-it": ["bf16", "fp16", "nf4", "nf4_bf16", "fp4", "int8", "awq", "gptq"],
             "gemma2-9b-it": ["bf16", "fp16", "nf4", "nf4_bf16", "fp4", "int8"]}
FMT_W = {"bf16": "bfloat16", "fp16": "float16", "nf4": "NF4", "nf4_bf16": "NF4", "fp4": "FP4", "int8": "INT8",
         "awq": "AWQ", "gptq": "GPTQ"}
FMT_C = {"bf16": "bfloat16", "fp16": "float16", "nf4": "float16", "nf4_bf16": "bfloat16", "fp4": "float16",
         "int8": "float16", "awq": "float16", "gptq": "float16"}
FMT_L = dict(FMT_W, nf4_bf16="NF4 with bfloat16 compute")
MSHORT = {"llama31-8b-it": "Llama~3.1", "gemma2-9b-it": "Gemma~2"}
LABN = {"A": "entailment", "B": "neutral", "C": "contradiction"}


def _fmt_key(m, f):
    return f"{m}-{f}_{f}" if f in ("awq", "gptq") else f"{m}_{f}"


def _fmt_inputs():
    """Inputs of the two weight-format tables; None until every panel format is complete. The bfloat16 reference
    has its own rows in formats_tests.csv (ref = none, no interaction)."""
    fr, ft, fb = (os.path.join(A, x) for x in ("rel_summary.json", "formats_tests.csv", "baseline_fit.csv"))
    if not all(os.path.exists(x) for x in (fr, ft, fb)):
        return None
    J = json.load(open(fr)); Fs = J.get("formats", {})
    Bs = {(r["model"], r["fmt"], r["ref"], r["task"]): r for r in J.get("formats_base", [])}
    if not all(_fmt_key(m, f) in Fs for m, fl in FMT_PANEL.items() for f in fl) or len(Bs) != 42:
        return None
    F = pd.read_csv(ft)
    if not all(((F.model == m) & (F.fmt == f) & (F.ref == ("none" if f == "bf16" else "bf16"))).sum() == 27
               for m, fl in FMT_PANEL.items() for f in fl):
        return None
    F = F.set_index(["model", "fmt", "ref", "task", "cond"])
    BF = pd.read_csv(fb).set_index(["model", "fmt", "set", "task"])
    return Fs, Bs, F, BF


def formats_table():
    """Weight-format panel, summary (rel_summary.json formats and formats_base, formats_tests.csv of an_v3_rel;
    discovery set): baseline accuracy per task (bold if it differs from bfloat16: exact McNemar test, Holm over the
    three tasks of a model and format), share of the most frequent MultiNLI baseline label, mean flip rate, the number
    of significant tests among the 27 of a model and format, and the number of cells whose effect differs from
    bfloat16 (sign-flip test, Holm over the 27 cells)."""
    X = _fmt_inputs()
    if X is None:
        return None
    Fs, Bs, F, BF = X
    rows, labs = [], {}
    for i, (m, fl) in enumerate(FMT_PANEL.items()):
        rows.append(("\\midrule " if i else "") + f"\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{{NAME[m]}}}}} \\\\")
        # unrounded values come from formats_tests.csv, formats_base and baseline_fit.csv; the per-task summaries of
        # rel_summary.json formats are rounded to two decimals and only serve as a check
        gb = F.xs((m, "bf16", "none"), level=["model", "fmt", "ref"])
        accb = {t: gb.xs(t, level="task").acc_base.iloc[0] for t in ("mnli", "bbh_date", "arc")}
        for f in fl:
            v = Fs[_fmt_key(m, f)]
            g = F.xs((m, f, "none" if f == "bf16" else "bf16"), level=["model", "fmt", "ref"])
            assert len(g) == 27 and int((g.p_holm < .05).sum()) == v["n_sig"], (m, f)
            assert int(((g.p_holm < .05) & (g.delta > 0)).sum()) == v["n_improve"], (m, f)
            assert abs(g.flip.mean() - v["mean_flip"]) < 1e-9, (m, f)
            cells = [FMT_W[f], FMT_C[f]]
            for t in ("mnli", "bbh_date", "arc"):
                a = g.xs(t, level="task").acc_base.iloc[0]
                assert abs(v["tasks"][t]["acc_base"] - a) < .006, (m, f, t)
                if f == "bf16":
                    assert abs(BF.loc[(m, "bf16", "disc", t), "acc_base"] - a) < 1e-6, (m, t)
                    cells.append(f"{_rnd(a):.1f}")
                else:
                    b = Bs[(m, f, "bf16", t)]
                    assert abs(b["acc_fmt"] - a) < 1e-5 and abs(b["acc_ref"] - accb[t]) < 1e-5, (m, f, t)
                    cells.append(bold_if(f"{_rnd(a):.1f}", b["p_holm"] < .05))
            if f == "bf16":
                lab, top = BF.loc[(m, "bf16", "disc", "mnli"), ["top_label", "top_share"]]
            else:
                lab, top = Bs[(m, f, "bf16", "mnli")]["top_label"], Bs[(m, f, "bf16", "mnli")]["top_share"]
            assert abs(top - v["tasks"]["mnli"]["top_share"]) < .006, (m, f)
            labs.setdefault(m, set()).add(lab)
            cells += [f"{_rnd(top):.1f}", f"{_rnd(v['mean_flip']):.1f}",
                      f"{v['n_sig']} ({v['n_improve']})", "--" if f == "bf16" else str(int((g.p_int_holm < .05).sum()))]
            rows.append(" & ".join(cells) + " \\\\")
    assert all(len(s) == 1 for s in labs.values()), labs
    ln = {m: next(iter(s)) for m, s in labs.items()}
    nb = {m: int((F.xs((m, "nf4_bf16", "nf4"), level=["model", "fmt", "ref"]).p_int_holm < .05).sum()) for m in FMT_PANEL}
    nbtxt = ("does not differ from NF4 with float16 compute in any cell" if all(v == 0 for v in nb.values())
             else "differs from NF4 with float16 compute in " + " and ".join(f"{v} cells for {MSHORT[m]}" for m, v in nb.items()))
    cap = (r"Weight-format panel on the discovery items (Section~\ref{subsec4.9}; settings in \ref{secA3a}). "
           r"Weights: storage format of the weights of the linear layers of the decoder (INT8: LLM.int8(), 8-bit weights with outlier "
           r"features in float16; AWQ and GPTQ: the public INT4 checkpoints); compute: precision of the activations. "
           r"Accuracy of the baseline prompt in \%; bold: differs from bfloat16 (exact McNemar test, Holm over the three "
           r"tasks of a model and format). Top: share of the most frequent MultiNLI baseline label (\%), which is "
           f"{ln['llama31-8b-it']} ({LABN[ln['llama31-8b-it']]}) for Llama~3.1 and {ln['gemma2-9b-it']} "
           f"({LABN[ln['gemma2-9b-it']]}) for Gemma~2 in every format. "
           r"FR: paired flip rate averaged over the 27 tests (\%). Sig.: tests with $p_{\mathrm{Holm}}<0.05$ among the "
           r"27 tests of a model and format (exact McNemar test), with the number of improvements in parentheses. Int.: "
           r"cells whose effect differs from bfloat16 (sign-flip test, Holm over the 27 cells of a model and format, "
           r"a smaller family than the 81 cells of the primary interaction test in Table~\ref{tab:interaction}); NF4 "
           f"with bfloat16 compute {nbtxt}.")
    out = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize\setlength{\tabcolsep}{3pt}",
           f"\\caption{{{cap}}}\\label{{tab:formats}}", r"\begin{tabular}{@{}llrrrrrrr@{}}", r"\toprule",
           r" & & \multicolumn{3}{c}{Accuracy} & & & & \\", r"\cmidrule(lr){3-5}",
           r"Weights & Compute & MNLI & BBH & ARC & Top & FR & Sig. & Int. \\", r"\midrule"]
    out += rows + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(T, "formats.tex"), "w").write("\n".join(out) + "\n")
    return len(rows)


def _and(xs):
    if len(xs) <= 2:
        return " and ".join(xs)
    return ", ".join(xs[:-1]) + ", and " + xs[-1]


def formats_mnli_table():
    """Weight-format panel, MultiNLI effects (formats_tests.csv of an_v3_rel; discovery set): paired accuracy change of
    the nine perturbations in every format (bold: Holm over the 27 tests of a model and format; underlined: differs
    from bfloat16, sign-flip test, Holm over the 27 cells). The caption lists the significant effects on BBH and
    ARC, which are written from the same file."""
    X = _fmt_inputs()
    if X is None:
        return None
    Fs, Bs, F, BF = X
    rows = []
    for i, (m, fl) in enumerate(FMT_PANEL.items()):
        pad = [""] * (8 - len(fl))
        rows.append(("\\midrule " if i else "") + f"\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{{NAME[m]}}}}} \\\\")
        rows.append(" & ".join(["Weights"] + [FMT_W[f] for f in fl] + pad) + " \\\\")
        rows.append(" & ".join(["Compute"] + [FMT_C[f] for f in fl] + pad) + " \\\\")
        rows.append(f"\\cmidrule(lr){{2-{len(fl) + 1}}}")
        acc = [F.loc[(m, f, "none" if f == "bf16" else "bf16", "mnli", "lex_typo"), "acc_base"] for f in fl]
        assert all(abs(a - Fs[_fmt_key(m, f)]["tasks"]["mnli"]["acc_base"]) < .006 for a, f in zip(acc, fl)), m
        rows.append(" & ".join(["Baseline accuracy"] + [f"{_rnd(a):.1f}" for a in acc] + pad) + " \\\\")
        for c in PERT:
            cells = []
            for f in fl:
                x = F.loc[(m, f, "none" if f == "bf16" else "bf16", "mnli", c)]
                if f != "bf16":
                    xb = F.loc[(m, "bf16", "none", "mnli", c)]
                    assert abs(x["delta_ref"] - xb["delta"]) < 1e-9, (m, f, c)
                s = bold_if(sgn(x["delta"]), x["p_holm"] < .05)
                cells.append("\\underline{" + s + "}" if f != "bf16" and x["p_int_holm"] < .05 else s)
            rows.append(" & ".join([tt(c)] + cells + pad) + " \\\\")
    O = F.reset_index()
    O = O[(O.task != "mnli") & (O.p_holm < .05) & ((O.ref == "bf16") | (O.fmt == "bf16"))]
    parts = []
    for t in ("bbh_date", "arc"):
        o = O[O.task == t]
        if len(o) == 0:
            parts.append(f"no effect on {TASKN[t]} is significant in any format")
            continue
        items = [f"{tt(c)} of {MSHORT[m]} in " + _and([f"{FMT_L[f]} ({sgn(d)})" for f, d in zip(g.fmt, g.delta)])
                 for (m, c), g in o.groupby(["model", "cond"], sort=False)]
        parts.append(f"on {TASKN[t]}, the significant effects are " + "; ".join(items))
    other = (parts[0][0].upper() + parts[0][1:] + "; " + parts[1] + ".")
    cap = (r"Paired accuracy change (pp) of the nine perturbations on MultiNLI in every format of the weight-format "
           r"panel, discovery items (Section~\ref{subsec4.9}; formats as in Table~\ref{tab:formats}). Bold: "
           r"$p_{\mathrm{Holm}}<0.05$ (exact McNemar test, Holm over the 27 tests of a model and format on the three "
           r"tasks). Underlined: the effect differs from bfloat16 (sign-flip test, Holm over the 27 cells of a "
           r"model and format). These families are smaller than those of the primary tests (Tables~\ref{tab:cells_nf4} "
           r"and~\ref{tab:interaction}), so the typo effects of NF4 Llama~3.1 (the MultiNLI difference and the ARC harm) "
           r"count as significant here but not there. " + other)
    out = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize\setlength{\tabcolsep}{3pt}",
           f"\\caption{{{cap}}}\\label{{tab:formatsmnli}}", r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule"]
    out += rows + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(T, "formats_mnli.tex"), "w").write("\n".join(out) + "\n")
    return len(rows)


PQ_CFG = ["bf16", "nf4_bf16 q0", "nf4_bf16 q1", "nf4_bf16 q2", "nf4_bf16 q3", "nf4_bf16 attn", "nf4_bf16 mlp",
          "nf4_bf16", "nf4"]


def partial_table():
    """Partial quantization (partial_quant.csv of an_v3_mech; MultiNLI, discovery and replication items pooled):
    baseline accuracy, share of the most frequent bfloat16 baseline label and changed baseline answers against
    bfloat16 (bold: exact McNemar test, Holm over the eight configurations of a model), and the paired accuracy change
    of the nine perturbations (bold: exact McNemar test, Holm over the nine perturbations of a configuration)."""
    fn = os.path.join(A, "partial_quant.csv")
    if not os.path.exists(fn):
        return None
    P = pd.read_csv(fn)
    ms = [m for m in ("llama31-8b-it", "olmo2-7b-it") if set(PQ_CFG) <= set(P[P.model == m].config)]
    if not ms:
        return None
    rows, refs, ns = [], {}, set()
    for i, m in enumerate(ms):
        g = P[P.model == m].set_index("config").loc[PQ_CFG]
        ref = g.loc["nf4", "ref_label"]
        assert g.loc["bf16", "top_label"] == ref and (g.iloc[1:].ref_label == ref).all(), m
        refs[m] = ref; ns |= set(g.n)
        rows.append(("\\midrule " if i else "") + f"\\multicolumn{{10}}{{@{{}}l}}{{\\emph{{{NAME[m]}}}}} \\\\")
        acc = [f"{_rnd(g.loc['bf16', 'acc_base']):.1f}"]
        shr = [f"{_rnd(g.loc['bf16', 'top_share']):.1f}"]
        chg = ["--"]
        for c in PQ_CFG[1:]:
            x = g.loc[c]
            assert abs(x.d_acc_vs_bf16 - (x.acc_base - g.loc["bf16", "acc_base"])) < 1e-9, (m, c)
            acc.append(bold_if(f"{_rnd(x.acc_base):.1f}", x.p_holm_acc_vs_bf16 < .05))
            shr.append(bold_if(f"{_rnd(x.share_ref):.1f}", x.p_holm_share_vs_bf16 < .05))
            chg.append(str(int(x.n_changed_vs_bf16)))
        rows.append(" & ".join(["Baseline accuracy"] + acc) + " \\\\")
        rows.append(" & ".join([f"Share of {ref} ({LABN[ref]})"] + shr) + " \\\\")
        rows.append(" & ".join(["Changed answers"] + chg) + " \\\\")
        rows.append("\\cmidrule(lr){2-10}")
        for c in PERT:
            rows.append(" & ".join([tt(c)] + [bold_if(sgn(g.loc[k, c]), g.loc[k, f"p_holm_{c}"] < .05) for k in PQ_CFG]) + " \\\\")
    assert len(ns) == 1, ns
    n = f"{int(next(iter(ns))):,}".replace(",", "{,}")
    cap = (r"Partial quantization on MultiNLI (Section~\ref{subsec4.7}; settings in \ref{secA3a}), " + n +
           r" items (discovery and replication items pooled). Every configuration "
           r"computes in bfloat16 except the last column, NF4 in all layers with float16 compute (the NF4 format of the "
           r"main experiment). Layer ranges count the decoder layers from the input. Baseline accuracy and share of the "
           r"most frequent bfloat16 baseline label in \%; bold: differs from bfloat16 (exact McNemar test, Holm over the "
           r"eight configurations of a model, separately for accuracy and share). Changed answers: baseline predictions that differ from bfloat16. Lower "
           r"rows: paired accuracy change (pp) of the nine perturbations; bold: $p_{\mathrm{Holm}}<0.05$ (exact McNemar "
           r"test, Holm over the nine perturbations of a configuration).")
    out = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize\setlength{\tabcolsep}{2.4pt}",
           f"\\caption{{{cap}}}\\label{{tab:partial}}", r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
           r" & & \multicolumn{4}{c}{NF4 weights in layers} & \multicolumn{4}{c}{NF4 weights in} \\",
           r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
           r" & bfloat16 & 1--8 & 9--16 & 17--24 & 25--32 & attention & MLP & all & all, float16 \\", r"\midrule"]
    out += rows + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(T, "partial.tex"), "w").write("\n".join(out) + "\n")
    return len(rows)


def _holm(p):
    """Holm adjustment, as holm() of an_v3_core (not imported here, so that the tables run on the synced copy)."""
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (m - k) * p[i])); adj[i] = run
    return adj


def free_table():
    """Free-form generation (E9, Section 4.9; pos_summary.json e9 of an_v3_pos): agreement with the constrained
    prediction, answers without a label, solution-first answers (all ten conditions), free-form baseline accuracy, and
    the nine paired effects under free-form scoring for the three core instruction models on the discovery items.
    Bold: free-form p_Holm < 0.05 (Holm over the 27 tests of a model and format, as stored). The caption states that
    Holm over the 81 tests of a format gives the same set; this is checked here. Asterisk: p_Holm < 0.05 in the
    primary analysis of the constrained predictions (cells.csv, family confirm81_<fmt>_any)."""
    fn = os.path.join(A, "pos_summary.json")
    if not os.path.exists(fn):
        return None
    E = {(r["model"], r["fmt"], r["task"]): r for r in json.load(open(fn)).get("e9", [])}
    if not all((m, f, t) in E and "by_cond" in E[(m, f, t)] for m, f in POS_COLS for t in ("mnli", "bbh_date", "arc")):
        return None
    for f in ("bf16", "nf4"):        # same significant set with Holm over the 81 free-form tests of a format
        X = [(E[(m, f, t)]["effects"][c]) for m, ff in POS_COLS if ff == f for t in ("mnli", "bbh_date", "arc")
             for c in PERT]
        assert [x["p_holm"] < .05 for x in X] == [p < .05 for p in _holm([x["p"] for x in X])], f
    C = pd.read_csv(os.path.join(A, "cells.csv"))
    C = C[(C.rule == "any") & (C.set == "disc") & C.family.isin(["confirm81_bf16_any", "confirm81_nf4_any"])]
    C = C.set_index(["model", "fmt", "task", "cond"])
    tot = lambda r, k: sum(v[k] for v in r["by_cond"].values())

    def pct(k):
        return lambda r: f"{_rnd(100 * tot(r, k) / tot(r, 'n')):.1f}"

    def eff(c):
        def g(r, m, f, t):
            x = r["effects"][c]
            s = sgn(x["delta"])
            if C.loc[(m, f, t, c), "p_holm"] < .05:
                s = s[:-1] + "^{\\ast}$"
            return "\\textbf{\\boldmath " + s + "}" if x["p_holm"] < .05 else s
        return g

    rows = []
    for t in ("mnli", "bbh_date", "arc"):
        rows.append(("\\midrule " if t != "mnli" else "") + f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{TASKHEAD[t]}}}}} \\\\")
        for lab, fn_ in (("Agreement (\\%)", pct("agree")), ("No label (\\%)", pct("none")),
                         ("Solution first (\\%)", pct("sol")),
                         ("Baseline accuracy", lambda r: f"{_rnd(r['acc_free_base']):.1f}")):
            rows.append(" & ".join([lab] + [fn_(E[(m, f, t)]) for m, f in POS_COLS]) + " \\\\")
        for c in PERT:
            rows.append(" & ".join([tt(c)] + [eff(c)(E[(m, f, t)], m, f, t) for m, f in POS_COLS]) + " \\\\")
    cap = (r"Free-form generation, core instruction models, discovery items (Sections~\ref{subsec3.4} and~\ref{subsec4.9}). "
           r"Agreement: share of the answers (all ten conditions) whose label equals the constrained prediction; no "
           r"label: share without a label (counted as wrong); solution first: share with the label after at least 40 "
           r"characters. Baseline accuracy in \%; perturbation rows: paired accuracy changes in pp. "
           r"Bold: $p_{\mathrm{Holm}}<0.05$ (exact McNemar test, Holm over the 27 tests of a model and format; Holm "
           r"over the 81 tests of a format gives the same set). $^{\ast}$: $p_{\mathrm{Holm}}<0.05$ for the "
           r"constrained predictions (Tables~\ref{tab:cells_bf16} and~\ref{tab:cells_nf4}).")
    out = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize\setlength{\tabcolsep}{3pt}",
           f"\\caption{{{cap}}}\\label{{tab:free}}", r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule"]
    out += HEAD6 + [r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(T, "free.tex"), "w").write("\n".join(out) + "\n")
    return len(rows)


def pool_table():
    """Instruction pool (Section 4.4; rel_summary.json pool of an_v3_rel part B): baseline accuracy of the shared
    instruction, best and worst of the ten, rank of the shared instruction, cross-fitted held-out accuracy of the
    selected instruction, and the held-out paired change of the automatic perturbation (of seven) with the largest and
    with the smallest change on the selection half, under the shared and the selected instruction (*_xfit keys; means
    over both directions of 1,000 splits)."""
    fn = os.path.join(A, "rel_summary.json")
    S = json.load(open(fn)) if os.path.exists(fn) else {}
    if "pool" not in S:
        return None
    R = {(r["model"], r["fmt"], r["task"]): r for r in S["pool"]}
    if not all((m, f, t) in R for m, f in POS_COLS for t in ("mnli", "bbh_date", "arc")):
        return None
    for r in R.values():         # with both directions of every split, the held-out shared accuracy is the full one
        assert abs(r["heldout_shared"] - r["acc_shared"]) < 0.006, r
    acc = lambda k: (lambda r: f"{_rnd(r[k]):.1f}")
    rows = []
    for t in ("mnli", "bbh_date", "arc"):
        rows.append(("\\midrule " if t != "mnli" else "") + f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{TASKHEAD[t]}}}}} \\\\")
        for lab, fn_ in (("Shared instruction", acc("acc_shared")), ("Best of ten", acc("acc_best_full")),
                         ("Worst of ten", acc("acc_min")), ("Rank of the shared", lambda r: str(r["rank_shared"])),
                         ("Selected (held out)", acc("heldout_selected")),
                         ("$\\Delta_{\\max}$, shared", lambda r: sgn(r["shared_gain_xfit"])),
                         ("$\\Delta_{\\max}$, selected", lambda r: sgn(r["selected_gain_xfit"])),
                         ("$\\Delta_{\\min}$, shared", lambda r: sgn(r["shared_harm_xfit"])),
                         ("$\\Delta_{\\min}$, selected", lambda r: sgn(r["selected_harm_xfit"]))):
            rows.append(" & ".join([lab] + [fn_(R[(m, f, t)]) for m, f in POS_COLS]) + " \\\\")
    cap = (r"Instruction pool, core instruction models, discovery items (Section~\ref{subsec4.4}; instructions in "
           r"Table~\ref{tab:pool}). Baseline accuracy (\%) of the shared instruction (candidate 0), of the best and "
           r"the worst of the ten instructions, and rank of the shared instruction (1: best; ties share the better "
           r"rank). Selected: accuracy on the held-out half of the instruction that is best on the other half. "
           r"$\Delta_{\max}$ and $\Delta_{\min}$: paired accuracy change (pp) on the held-out half of the automatic "
           r"perturbation (of seven) with the largest and with the smallest change on the other half, under the shared and "
           r"under the selected instruction. Choosing the perturbation on the other half avoids the upward bias of a "
           r"maximum taken on the held-out half; where no perturbation has a real effect, $\Delta_{\max}$ can therefore "
           r"be negative and $\Delta_{\min}$ positive. "
           r"Held-out values are means over both directions of 1{,}000 random half splits (descriptive, without a test). Candidate 0 repeats the "
           r"prompts of the primary analysis in different batches, so its accuracy differs from the primary baselines "
           r"(Figure~\ref{fig:baseline}) "
           f"by at most {_cand0_bounds()[0]}\\,pp (numerical noise).")
    out = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize\setlength{\tabcolsep}{3pt}",
           f"\\caption{{{cap}}}\\label{{tab:poolres}}", r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule"]
    out += HEAD6 + [r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(T, "poolres.tex"), "w").write("\n".join(out) + "\n")
    return len(rows)


def _cand0_bounds():
    """Largest |accuracy| and |effect| difference between candidate 0 of the pool runs and the primary analysis
    (same prompts, other batches): baseline accuracy against cells.csv acc_base, effects from pool_cand0 of
    rel_summary.json (both formats)."""
    S = json.load(open(os.path.join(A, "rel_summary.json")))
    C = pd.read_csv(os.path.join(A, "cells.csv"))
    C = C[(C.rule == "any") & (C.set == "disc") & C.family.isin(["confirm81_bf16_any", "confirm81_nf4_any"])]
    base = C.drop_duplicates(["model", "fmt", "task"]).set_index(["model", "fmt", "task"]).acc_base
    acc = max(abs(r["acc_shared"] - base[(r["model"], r["fmt"], r["task"])]) for r in S["pool"])
    eff = max(v["max_abs_delta_diff"] for v in S["pool_cand0"].values())
    ub = lambda x: f"{np.ceil(round(x * 10, 2)) / 10:.1f}"     # upper bounds: round up (inputs carry 4 decimals)
    return ub(acc), ub(eff)


POOL_CELLS = [("llama31-8b-it", "bf16", ["lex_typo"]), ("gemma2-9b-it", "bf16", ["struct_inst_first", "ctx_role"]),
              ("llama31-8b-it", "nf4", ["struct_inst_first", "fmt_separators", "lex_lowercase", "lex_typo"]),
              ("gemma2-9b-it", "nf4", ["struct_inst_first"])]
POOL_EXTRA = {("llama31-8b-it", "nf4", "lex_typo")}   # not significant in the primary analysis; discussed in Section 4.4


def pool_cells_table():
    """The primary significant effects on MultiNLI whose perturbation can be applied to every instruction (cells.csv,
    families confirm81_<fmt>_any, p_Holm < 0.05; the two rewrites are not in the pool), under each of the ten
    instructions (pool_effects.csv of an_v3_rel part B). Bold: p_Holm < 0.05 (exact McNemar test, Holm over the 63
    tests of a format and instruction: three models, three tasks, seven perturbations)."""
    fe = os.path.join(A, "pool_effects.csv")
    if not os.path.exists(fe):
        return None
    E = pd.read_csv(fe)
    E["p_holm"] = np.nan
    for _, g in E.groupby(["fmt", "cand"]):
        assert len(g) == 63, len(g)
        E.loc[g.index, "p_holm"] = _holm(g.p.values)
    C = pd.read_csv(os.path.join(A, "cells.csv"))
    C = C[(C.rule == "any") & (C.set == "disc") & C.family.isin(["confirm81_bf16_any", "confirm81_nf4_any"])]
    sig = {(r.model, r.fmt, r.cond) for r in C[(C.p_holm < .05) & (C.task == "mnli")].itertuples()}
    listed = {(m, f, c) for m, f, cs in POOL_CELLS for c in cs} - POOL_EXTRA
    assert not POOL_EXTRA & sig
    assert sig - listed == {("llama31-8b-it", "nf4", "lex_rewrite"), ("llama31-8b-it", "nf4", "instruction_rewrite")}, sig
    assert listed <= sig
    assert set(C[(C.p_holm < .05)].task) == {"mnli"}
    E = E[E.task == "mnli"].set_index(["model", "fmt", "cond", "cand"])
    B = E.groupby(level=["model", "fmt", "cand"]).acc_base.first()
    rows = []
    for m, f, cs in POOL_CELLS:
        rows.append(("\\midrule " if rows else "") + f"\\multicolumn{{11}}{{@{{}}l}}{{\\emph{{{SHORT15[m]}, {FMTN[f]}}}}} \\\\")
        rows.append(" & ".join(["Baseline accuracy"] + [f"{_rnd(B[(m, f, k)]):.1f}" for k in range(10)]) + " \\\\")
        for c in cs:
            cells = []
            for k in range(10):
                x = E.loc[(m, f, c, k)]
                s = sgn(x.delta)
                cells.append("\\textbf{\\boldmath " + s + "}" if x.p_holm < .05 else s)
            rows.append(" & ".join([tt(c)] + cells) + " \\\\")
    cap = (r"Primary effects on MultiNLI under each instruction of the pool (Section~\ref{subsec4.4}; discovery items). "
           r"Rows: the effects that are significant in the primary analysis and whose perturbation can be applied to "
           r"any instruction (all except the two rewrites of NF4 Llama~3.1), and the typo edit of NF4 Llama~3.1, which "
           r"is not significant in the primary analysis (Section~\ref{subsec4.2}). Columns: candidate instruction (0: shared; "
           r"Table~\ref{tab:pool}). Baseline accuracy in \%, paired accuracy changes in pp. Bold: "
           r"$p_{\mathrm{Holm}}<0.05$ (exact McNemar test, Holm over the 63 tests of a format and instruction: three "
           r"models, three tasks, seven perturbations). Candidate 0 repeats the prompts of the primary analysis in different "
           r"batches, so its baseline accuracy and its effects differ from the primary analysis (Figure~\ref{fig:baseline}, "
           r"Tables~\ref{tab:cells_bf16} and~\ref{tab:cells_nf4}) by at most "
           f"{_cand0_bounds()[0]} and {_cand0_bounds()[1]}\\,pp (numerical noise).")
    out = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize\setlength{\tabcolsep}{3pt}",
           f"\\caption{{{cap}}}\\label{{tab:poolcells}}", r"\begin{tabular}{@{}lrrrrrrrrrr@{}}", r"\toprule",
           "Instruction & " + " & ".join(str(k) for k in range(10)) + r" \\", r"\midrule"]
    out += rows + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(T, "poolcells.tex"), "w").write("\n".join(out) + "\n")
    return len(rows)


def interaction15_table():
    """NF4 against bfloat16 for the 15 instruction-tuned models on the discovery items (an_v3_repcheck part C):
    baseline accuracies with their paired change (exact McNemar test, Holm over the three tasks of a model) and the
    cells whose effect differs between the formats (sign-flip test, Holm over the 27 cells of a model)."""
    fi, fb = (os.path.join(A, "checks", f) for f in ("interaction15_disc.csv", "interaction15_baselines.csv"))
    if not all(os.path.exists(f) for f in (fi, fb)):
        return None
    I, B = pd.read_csv(fi), pd.read_csv(fb)
    F = pd.read_csv(os.path.join(A, "formats_tests.csv"))     # same test and family as the weight-format panel
    for m in ("llama31-8b-it", "gemma2-9b-it"):
        x = F[(F.model == m) & (F.fmt == "nf4") & (F.ref == "bf16")].set_index(["task", "cond"])
        y = I[I.model == m].set_index(["task", "cond"]).reindex(x.index)
        assert np.allclose(x.p_int_holm.values, y.p_int_holm.values) and np.allclose(x["diff"].values, y["diff"].values), m
    assert set(I.model) == set(SHORT15) and set(B.model) == set(SHORT15)
    rows = []
    for m in SHORT15:
        b = B[B.model == m].set_index("task"); g = I[(I.model == m) & (I.p_int_holm < .05)]
        acc = [f"{_rnd(b.loc[t].acc_bf16):.1f} / {_rnd(b.loc[t].acc_nf4):.1f}" + ("$^{\\ast}$" if b.loc[t].p_holm < .05 else "")
               for t in ("mnli", "bbh_date", "arc")]
        cells = "; ".join(f"{TASKN[t]} {tt(c)} ({sgn(x)} / {sgn(y)})"
                          for t, c, x, y in zip(g.task, g.cond, g.delta_bf16, g.delta_nf4)) or "none"
        rows.append(f"{SHORT15[m]} & " + " & ".join(acc) + f" & {cells} \\\\")
    cap = (r"NF4 against bfloat16 for the 15 instruction-tuned models, discovery items (Section~\ref{subsec4.2}). "
           r"Baseline accuracy in bfloat16 / NF4 (\%); $^{\ast}$: the paired change of the baseline is significant "
           r"(exact McNemar test, Holm over the three tasks of a model). Last column: cells whose effect differs between "
           r"the formats (sign-flip test as in Table~\ref{tab:interaction}, Holm over the 27 cells of a model), with "
           r"the paired accuracy change (pp) in bfloat16 / NF4.")
    out = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize\setlength{\tabcolsep}{3pt}",
           f"\\caption{{{cap}}}\\label{{tab:inter15}}", r"\begin{tabular}{@{}lrrr>{\raggedright\arraybackslash}p{5.7cm}@{}}", r"\toprule",
           r"Model & MNLI & BBH & ARC & Cells that differ between the formats (bfloat16 / NF4) \\", r"\midrule"]
    out += rows + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(T, "inter15.tex"), "w").write("\n".join(out) + "\n")
    return len(rows)


if __name__ == "__main__":
    for fmt in ("bf16", "nf4"):
        print(fmt, cell_table(fmt))
    summary_table(); print(open(os.path.join(T, "confirm_summary.tex")).read())
    print("models", models_table())
    print("interaction", interaction_table(), "equivalence", equivalence_table())
    print("base_fit", base_fit_table(), "base_sig", base_sig_table())
    print("fit15", fit15_table())
    print("pos", pos_table())
    print("controls", controls_table(), "seeds", seeds_table(), "nosys", nosys_table(), "calib", calib_table(),
          "ladder", ladder_table())
    print("formats", formats_table(), "formats_mnli", formats_mnli_table())
    print("partial", partial_table())
    print("free", free_table())
    print("poolres", pool_table(), "poolcells", pool_cells_table())
    print("inter15", interaction15_table())
