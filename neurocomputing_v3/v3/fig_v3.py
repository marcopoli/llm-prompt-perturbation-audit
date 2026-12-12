"""Figures of the v3 paper, drawn from the analysis_v3 outputs (run after the an_v3_*.py scripts).
Writes figures_v3/*.pdf. Missing inputs skip the corresponding figure."""
import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HOME = os.environ.get("V3HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
A = os.path.join(HOME, "analysis_v3"); F = os.path.join(HOME, "figures_v3"); os.makedirs(F, exist_ok=True)
PERT = ["lex_rewrite", "lex_typo", "lex_lowercase", "struct_inst_first", "ctx_role", "ctx_irrelevant",
        "fmt_caps", "fmt_separators", "instruction_rewrite"]
COL = {"llama31-8b-it": "#3f74b4", "gemma2-9b-it": "#5b9e8c", "qwen25-7b-it": "#c4893a",
       "llama31-8b-base": "#9db8dc", "gemma2-9b-base": "#a9d0c4", "qwen25-7b-base": "#e2c08f"}
NAME = {"llama31-8b-it": "Llama 3.1 8B Inst.", "gemma2-9b-it": "Gemma 2 9B IT", "qwen25-7b-it": "Qwen 2.5 7B Inst.",
        "llama31-8b-base": "Llama 3.1 8B base", "gemma2-9b-base": "Gemma 2 9B base", "qwen25-7b-base": "Qwen 2.5 7B base"}
TASKN = {"mnli": "MNLI", "bbh_date": "BBH date", "arc": "ARC-C", "mnli_fm": "MNLI (format-matched)"}
FMTN = {"bf16": "bfloat16", "nf4": "NF4"}
CORE_IT = ["llama31-8b-it", "gemma2-9b-it", "qwen25-7b-it"]
CORE = CORE_IT + ["llama31-8b-base", "gemma2-9b-base", "qwen25-7b-base"]
plt.rcParams.update({"font.family": "serif", "font.size": 9})


def have(*names):
    return all(os.path.exists(os.path.join(A, n)) for n in names)


def fig_baseline():
    if not have("baseline_fit.csv"):
        return
    B = pd.read_csv(os.path.join(A, "baseline_fit.csv")); B = B[(B.set == "disc") & B.model.isin(CORE)]
    chance = {"mnli": 33.3, "bbh_date": 17.2, "arc": 25.0}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
    for ax, t in zip(axes, ["mnli", "bbh_date", "arc"]):
        x = np.arange(len(CORE)); w = 0.38
        for k, (fmt, hatch) in enumerate((("bf16", ""), ("nf4", "///"))):
            v = np.array([B[(B.model == m) & (B.fmt == fmt) & (B.task == t)].acc_base.mean() for m in CORE])
            nn = {"mnli": 300, "bbh_date": 250, "arc": 300}[t]
            ph = v / 100; z = 1.959964; den = 1 + z * z / nn             # 95% Wilson score interval
            cen = (ph + z * z / (2 * nn)) / den; half = z * np.sqrt(ph * (1 - ph) / nn + z * z / (4 * nn * nn)) / den
            err = np.vstack([v - 100 * (cen - half), 100 * (cen + half) - v])
            ax.bar(x + (k - 0.5) * w, v, w, color=[COL[m] for m in CORE], hatch=hatch, edgecolor="#333333", lw=0.4,
                   label=FMTN[fmt], yerr=err, error_kw=dict(lw=0.6, capsize=1.5, ecolor="#222222"))
        ax.axhline(chance[t], color="#555555", ls=":", lw=0.8)
        ax.set_xticks([1, 4]); ax.set_xticklabels(["instruction-tuned", "base"], fontsize=7)
        ax.set_title(TASKN[t]); ax.set_ylim(0, 100)
    axes[0].set_ylabel("Baseline accuracy (%)")
    h = [plt.Rectangle((0, 0), 1, 1, fc="white", ec="#333333", hatch=hh) for hh in ("", "///")]
    h += [plt.Rectangle((0, 0), 1, 1, fc=COL[m], ec="#333333", lw=0.4) for m in CORE_IT]
    fig.legend(h, ["bfloat16", "NF4", "Llama 3.1 8B", "Gemma 2 9B", "Qwen 2.5 7B"], loc="upper center", ncol=5,
               frameon=False, bbox_to_anchor=(0.5, 1.06), fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(F, "fig_baseline.pdf"), bbox_inches="tight"); plt.close(fig)


def fig_heatmap():
    if not have("cells.csv"):
        return
    C = pd.read_csv(os.path.join(A, "cells.csv"))
    C = C[(C.rule == "any") & (C.set == "disc") & C.model.isin(CORE_IT) & C.task.isin(["mnli", "bbh_date", "arc"]) & C.cond.isin(PERT)]
    R = pd.read_csv(os.path.join(A, "replication.csv")) if have("replication.csv") else pd.DataFrame()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.9), sharey=True)
    cols = [(t, m) for t in ["mnli", "bbh_date", "arc"] for m in CORE_IT]
    for ax, fmt in zip(axes, ("bf16", "nf4")):
        M = np.full((len(PERT), len(cols)), np.nan); S = np.zeros_like(M, dtype=object)
        for j, (t, m) in enumerate(cols):
            for i, c in enumerate(PERT):
                g = C[(C.fmt == fmt) & (C.task == t) & (C.model == m) & (C.cond == c)]
                if len(g):
                    M[i, j] = g.delta.iloc[0]
                    if g.p_holm.iloc[0] < .05:
                        rr = R[(R.family == f"confirm81_{fmt}_any") & (R.model == m) & (R.task == t) & (R.cond == c)] if len(R) else []
                        S[i, j] = "**" if len(rr) and bool(rr.replicated.iloc[0]) else "*"
        im = ax.imshow(M, cmap="RdBu", vmin=-20, vmax=20, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if not np.isnan(M[i, j]):
                    v = int(round(M[i, j]))
                    ax.text(j, i, f"{v:d}{S[i, j] if S[i, j] else ''}", ha="center", va="center", fontsize=5.5,
                            color="white" if abs(M[i, j]) > 12 else "black")
        ax.set_xticks(range(len(cols))); ax.set_xticklabels([NAME[m].split(" ")[0] for t, m in cols], rotation=90, fontsize=6.5)
        for k, t in enumerate(["mnli", "bbh_date", "arc"]):
            ax.text(k * 3 + 1, -0.85, TASKN[t], ha="center", va="bottom", fontsize=7)
            if k:
                ax.axvline(k * 3 - 0.5, color="black", lw=0.8)
        ax.set_title(FMTN[fmt], pad=18, fontsize=9, fontweight="bold")
    axes[0].set_yticks(range(len(PERT))); axes[0].set_yticklabels([p.replace("_", r"\_") if False else p for p in PERT], fontsize=7)
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02); cb.set_label(r"$\Delta_{\mathrm{acc}}$ (pp), positive = improvement")
    fig.savefig(os.path.join(F, "fig_heatmap.pdf"), bbox_inches="tight"); plt.close(fig)


def fig_forest():
    if not have("replication.csv"):
        return
    R = pd.read_csv(os.path.join(A, "replication.csv")); R = R[R.family.str.endswith("_any")]
    if R.empty:
        return
    R = R.sort_values(["family", "delta_disc"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, 0.32 * len(R) + 1.0))
    y = np.arange(len(R))[::-1]
    ax.errorbar(R.delta_disc, y + 0.15, xerr=[R.delta_disc - R.delta_disc_lo, R.delta_disc_hi - R.delta_disc], fmt="o",
                color="#333333", ms=4, lw=0.8, label="Discovery items")
    ax.errorbar(R.delta_rep, y - 0.15, xerr=[R.delta_rep - R.delta_rep_lo, R.delta_rep_hi - R.delta_rep], fmt="s",
                color="#3f74b4", ms=4, lw=0.8, label="Replication (new items)")
    ax.axvline(0, color="black", lw=0.7)
    ax.set_yticks(y); ax.set_yticklabels([f"{FMTN[f.split('_')[1]]}: {NAME[m].split(' ')[0]} {TASKN[t]} {c}" for f, m, t, c in
                                          zip(R.family, R.model, R.task, R.cond)], fontsize=7)
    ax.set_xlabel(r"$\Delta_{\mathrm{acc}}$ (pp) with 95% Tango score interval")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(F, "fig_forest.pdf"), bbox_inches="tight"); plt.close(fig)


def fig_tasks():
    if not have("task_asymmetry.csv", "cells.csv"):
        return
    T = pd.read_csv(os.path.join(A, "task_asymmetry.csv"))
    C = pd.read_csv(os.path.join(A, "cells.csv"))
    C = C[(C.rule == "any") & (C.set == "disc") & (C.task == "bbh_date") & C.cond.isin(PERT)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    tasks = ["mnli", "mnli_fm", "bbh_date", "arc"]
    for ax, fmt in zip(axes, ("bf16", "nf4")):
        x = np.arange(len(tasks)); w = 0.26
        for k, m in enumerate(CORE_IT):
            v = []
            for t in tasks:
                if t == "bbh_date":
                    g = C[(C.fmt == fmt) & (C.model == m)]; v.append(g.delta.abs().mean() if len(g) else np.nan)
                else:
                    g = T[(T.fmt == fmt) & (T.model == m) & (T.task == t)]; v.append(g.mean_abs_delta.iloc[0] if len(g) else np.nan)
            ax.bar(x + (k - 1) * w, v, w, color=COL[m], edgecolor="#333333", lw=0.4, label=NAME[m])
        ax.set_xticks(x); ax.set_xticklabels(["MNLI", "MNLI\nformat-matched", "BBH date*", "ARC-C"], fontsize=7)
        ax.set_title(FMTN[fmt])
    axes[0].set_ylabel(r"Mean $|\Delta_{\mathrm{acc}}|$ over 9 edits (pp)")
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(F, "fig_tasks.pdf"), bbox_inches="tight"); plt.close(fig)


def _r(x, d):
    """Round half away from zero (as tab_v3._rnd), for numbers printed in figures."""
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(round(float(x), 9))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def fig_relation():
    """Baseline accuracy against the largest gain over the nine perturbations for the 15 instruction-tuned models,
    per format (rows) and task (columns), with the in-sample and cross-fitted relation statistics (an_v3_rel A)."""
    if not have("rel_summary.json", "baseline_fit.csv"):
        return
    S = json.load(open(os.path.join(A, "rel_summary.json"))).get("relation15", {})
    tasks = ("mnli", "bbh_date", "arc")
    if not all(f"{f}_{t}" in S for f in ("bf16", "nf4") for t in tasks):
        return
    B = pd.read_csv(os.path.join(A, "baseline_fit.csv"))
    mass = B[B.set == "disc"].set_index(["model", "fmt", "task"]).mass_any
    pf = lambda p: "< 0.001" if p < 0.001 else f"= {_r(p, 3):.3f}"
    def holm3(ps):                # Holm over the three tasks of a format, as in tab_v3.fit15_table
        o = np.argsort(ps); out = np.empty(3); run = 0.0
        for k, i in enumerate(o):
            run = max(run, min(1.0, (3 - k) * ps[i])); out[i] = run
        return out
    xh = {f: dict(zip(tasks, holm3(np.array([S[f"{f}_{t}"]["x10k_perm_p"] for t in tasks])))) for f in ("bf16", "nf4")}
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.8), sharex="col", sharey="col")
    for i, fmt in enumerate(("bf16", "nf4")):
        for j, t in enumerate(tasks):
            ax, r = axes[i, j], S[f"{fmt}_{t}"]
            P = pd.DataFrame(r["points"])
            core = P.model.isin(CORE_IT).values
            low = np.array([mass.get((m, fmt, t), 1.0) < 0.5 for m in P.model])
            for sel, face, edge in ((~core & ~low, "#999999", "#333333"), (core, "#3f74b4", "#333333"),
                                    (low, "white", "#333333")):
                ax.scatter(P.acc[sel], P.max_gain[sel], s=20, facecolors=face, edgecolors=edge, linewidths=0.6, zorder=3)
            ax.axhline(0, color="black", lw=0.6)
            ax.text(0.97, 0.96, f"$\\rho = {_r(r['rho'], 2):.2f}$, $p_{{\\mathrm{{Holm}}}}$ {pf(r['perm_p_holm'])}\n"
                                f"cross-fitted ${_r(r['x10k_mean'], 2):.2f}$, $p_{{\\mathrm{{Holm}}}}$ {pf(xh[fmt][t])}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=6.5,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.0))
            if i == 0:
                ax.set_title(TASKN[t], fontsize=9)
            if i == 1:
                ax.set_xlabel("Baseline accuracy (%)")
            if j == 0:
                ax.set_ylabel(f"{FMTN[fmt]}\nlargest gain (pp)")
    for j, t in enumerate(tasks):   # headroom above the data for the statistics box (rows share the y axis)
        g = [p["max_gain"] for f in ("bf16", "nf4") for p in S[f"{f}_{t}"]["points"]]
        lo, hi = min(g + [0.0]), max(g); rg = hi - lo
        axes[0, j].set_ylim(lo - 0.08 * rg, hi + 0.45 * rg)
    from matplotlib.lines import Line2D
    mk = lambda face: Line2D([], [], marker="o", ls="", markersize=4.5, markerfacecolor=face, markeredgecolor="#333333")
    fig.legend([mk("#3f74b4"), mk("#999999"), mk("white")],
               ["core instruction model", "further instruction-tuned model", "median label mass below 0.5"],
               loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(F, "fig_relation.pdf"), bbox_inches="tight"); plt.close(fig)


def fig_margin():
    if not have("extra_summary.json"):
        return
    S = json.load(open(os.path.join(A, "extra_summary.json"))).get("auroc", {})
    if not S:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, fmt in zip(axes, ("bf16", "nf4")):
        q = S.get(fmt, {}).get("flip_by_quartile_task", {})
        x = np.arange(4); w = 0.26
        for k, t in enumerate(["mnli", "bbh_date", "arc"]):
            if t in q:
                ax.bar(x + (k - 1) * w, q[t], w, label=TASKN[t], color=["#3f74b4", "#c4893a", "#5b9e8c"][k], edgecolor="#333333", lw=0.4)
        ax.set_xticks(x); ax.set_xticklabels(["Q1 (low)", "Q2", "Q3", "Q4 (high)"]); ax.set_title(FMTN[fmt])
        ax.set_xlabel("Baseline margin quartile (within model and task)")
    axes[0].set_ylabel("Paired flip rate"); axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(F, "fig_margin.pdf"), bbox_inches="tight"); plt.close(fig)


def fig_lens():
    if not have("lens_curves.csv"):
        return
    C = pd.read_csv(os.path.join(A, "lens_curves.csv")); C = C[C.task == "mnli"]
    ms = [m for m in CORE_IT if set(C[C.model == m].fmt) == {"bf16", "nf4"}]
    if not ms:
        return
    fig, axes = plt.subplots(2, len(ms), figsize=(2.4 * len(ms) + 0.6, 4.2), squeeze=False)
    for j, m in enumerate(ms):
        g = C[C.model == m]
        lab = max([c for c in g.columns if c.startswith("share_") and g[c].notna().any()],
                  key=lambda c: g[g.fmt == "nf4"].set_index("layer")[c].iloc[-1])
        for fmt, ls in (("bf16", "-"), ("nf4", "--")):
            x = g[g.fmt == fmt].sort_values("layer")
            x = x[x.layer / x.layer.max() >= 0.4]
            rel = x.layer / g.layer.max()
            axes[0, j].plot(rel, x[lab], ls, color=COL[m], label=FMTN[fmt])
            axes[1, j].plot(rel, x.acc, ls, color=COL[m], label=FMTN[fmt])
        axes[0, j].set_title(NAME[m], fontsize=8)
        axes[0, j].set_ylabel(f"Share of items read as {lab.split('_')[1]} (%)" if j == 0 else "")
        axes[1, j].set_ylabel("Readout accuracy (%)" if j == 0 else ""); axes[1, j].set_xlabel("Relative layer depth")
        axes[1, j].axhline(33.3, color="#999999", ls=":", lw=0.7)
    axes[1, 0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(F, "fig_lens.pdf"), bbox_inches="tight"); plt.close(fig)


def fig_partial():
    if not have("partial_quant.csv"):
        return
    P = pd.read_csv(os.path.join(A, "partial_quant.csv"))
    ms = list(P.model.unique())
    fig, axes = plt.subplots(1, len(ms), figsize=(3.5 * len(ms), 2.8), squeeze=False)
    order = ["bf16", "nf4_bf16 q0", "nf4_bf16 q1", "nf4_bf16 q2", "nf4_bf16 q3", "nf4_bf16 attn", "nf4_bf16 mlp", "nf4_bf16", "nf4"]
    for ax, m in zip(axes[0], ms):
        g = P[P.model == m].set_index("config").reindex([o for o in order if o in set(P[P.model == m].config)])
        x = np.arange(len(g))
        ax.bar(x - 0.2, g.acc_base, 0.4, color="#3f74b4", label="Baseline accuracy")
        ax.bar(x + 0.2, g.top_share, 0.4, color="#c0504d", label="Top-label share")
        ax.set_xticks(x); ax.set_xticklabels([o.replace("nf4_bf16 ", "NF4 ").replace("nf4_bf16", "NF4 all\n(bf16 comp.)")
                                              .replace("nf4", "NF4 all\n(fp16 comp.)").replace("bf16", "bfloat16")
                                              for o in g.index], fontsize=6, rotation=45, ha="right")
        ax.set_title(m, fontsize=8); ax.set_ylim(0, 100)
    axes[0, 0].set_ylabel("%"); axes[0, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(F, "fig_partial.pdf"), bbox_inches="tight"); plt.close(fig)


def fig_mech():
    """Section 4.7. Top: logit lens on the discovery items (MultiNLI baseline prompt; bfloat16 and NF4 with float16
    compute; second half of the layers): share of items read as the most frequent bfloat16 baseline label and readout
    accuracy. Bottom: partial quantization on the pooled MultiNLI items: share of the same label and baseline accuracy."""
    if not have("lens_curves.csv", "partial_quant.csv"):
        return
    C = pd.read_csv(os.path.join(A, "lens_curves.csv")); C = C[C.task == "mnli"]
    P = pd.read_csv(os.path.join(A, "partial_quant.csv"))
    names = {"llama31-8b-it": "Llama 3.1 8B Instruct", "olmo2-7b-it": "OLMo 2 7B Instruct"}
    ms = [m for m in names if (P.model == m).sum() == 9 and {"bf16", "nf4"} <= set(C[C.model == m].fmt)]
    if not ms:
        return
    labn = {"A": "entailment", "B": "neutral", "C": "contradiction"}
    cfg = [("bf16", "bfloat16"), ("nf4_bf16 q0", "NF4: layers 1–8"), ("nf4_bf16 q1", "NF4: layers 9–16"),
           ("nf4_bf16 q2", "NF4: layers 17–24"), ("nf4_bf16 q3", "NF4: layers 25–32"),
           ("nf4_bf16 attn", "NF4: attention"), ("nf4_bf16 mlp", "NF4: MLP"), ("nf4_bf16", "NF4: all"),
           ("nf4", "NF4: all, fp16 comp.")]
    RED, BLUE = "#c0504d", "#3f74b4"
    fig, axes = plt.subplots(2, len(ms), figsize=(7.2, 4.4), squeeze=False, gridspec_kw=dict(height_ratios=[1, 1.25]))
    for j, m in enumerate(ms):
        g = P[P.model == m].set_index("config")
        ref = g.loc["nf4", "ref_label"]                       # most frequent bfloat16 baseline label
        assert g.loc["bf16", "top_label"] == ref, m
        share = g.share_ref.fillna(g.top_share)
        ax = axes[0, j]; L = C[C.model == m]; top = int(L.layer.max())
        for fmt, ls in (("bf16", "-"), ("nf4", "--")):
            x = L[(L.fmt == fmt) & (L.layer >= top // 2)].sort_values("layer")
            ax.plot(x.layer, x[f"share_{ref}"], ls, color=RED, lw=1.3)
            ax.plot(x.layer, x.acc, ls, color=BLUE, lw=1.3)
        ax.axhline(100 / 3, color="#999999", ls=":", lw=0.7)
        ax.set_xlim(top // 2, top); ax.set_ylim(0, 100); ax.set_xticks(range(top // 2, top + 1, 4))
        ax.set_xlabel("Layer"); ax.set_ylabel("% of discovery items" if j == 0 else "")
        ax.set_title(f"({'ab'[j]}) {names[m]}: logit lens ({ref} = {labn[ref]})", fontsize=8)
        ax = axes[1, j]
        xs = np.arange(len(cfg))
        ax.bar(xs - 0.2, [share[c] for c, _ in cfg], 0.38, color=RED)
        ax.bar(xs + 0.2, [g.loc[c, "acc_base"] for c, _ in cfg], 0.38, color=BLUE)
        ax.set_xticks(xs); ax.set_xticklabels([t for _, t in cfg], fontsize=6.5, rotation=40, ha="right")
        ax.set_ylim(0, 100); ax.set_ylabel("% of the 1,500 items" if j == 0 else "")
        ax.yaxis.grid(True, color="#dddddd", lw=0.5); ax.set_axisbelow(True)
        ax.set_title(f"({'cd'[j]}) {names[m]}: partial quantization", fontsize=8)
    h = [plt.Rectangle((0, 0), 1, 1, fc=RED), plt.Rectangle((0, 0), 1, 1, fc=BLUE),
         plt.Line2D([], [], color="#333333", ls="-", lw=1.3), plt.Line2D([], [], color="#333333", ls="--", lw=1.3)]
    fig.legend(h, ["share of the most frequent bfloat16 label", "accuracy", "bfloat16", "NF4"], loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03), fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(F, "fig_mech.pdf"), bbox_inches="tight"); plt.close(fig)


def fig_quadrant():
    if not have("cells.csv"):
        return
    C = pd.read_csv(os.path.join(A, "cells.csv"))
    C = C[(C.rule == "any") & (C.set == "disc") & C.model.isin(CORE_IT) & C.task.isin(["mnli", "bbh_date", "arc"]) & C.cond.isin(PERT)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for ax, fmt in zip(axes, ("bf16", "nf4")):
        for m in CORE_IT:
            g = C[(C.fmt == fmt) & (C.model == m)]
            ax.scatter(g.flip / 100, g.delta, s=22, c=COL[m], edgecolors="#333333", linewidths=0.4, label=NAME[m], zorder=3)
        ax.axhline(0, color="black", lw=0.7); ax.set_title(FMTN[fmt]); ax.set_xlabel("Paired flip rate FR")
    axes[0].set_ylabel(r"$\Delta_{\mathrm{acc}}$ (pp), positive = improvement"); axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(F, "fig_quadrant.pdf"), bbox_inches="tight"); plt.close(fig)


SHORTP = {"lex_rewrite": "lex. rewrite", "lex_typo": "typo", "lex_lowercase": "lowercase", "struct_inst_first": "instr. first",
          "ctx_role": "role", "ctx_irrelevant": "irrelevant", "fmt_caps": "caps", "fmt_separators": "separators",
          "instruction_rewrite": "instr. rewrite"}


def fig_interaction():
    """Effect of each perturbation in bfloat16 (x) and NF4 (y); cells with a Holm-significant format interaction
    (exact sign-flip test) are outlined and labeled. Points on the diagonal act the same in both formats."""
    if not have("format_interaction.csv"):
        return
    I = pd.read_csv(os.path.join(A, "format_interaction.csv")); I = I[I.rule == "any"]
    MK = {"mnli": "o", "bbh_date": "s", "arc": "^"}
    sets = [s_ for s_ in ("disc", "rep") if (I.set == s_).any()]
    fig, axes = plt.subplots(1, len(sets), figsize=(3.6 * len(sets), 3.4), squeeze=False)
    for ax, sset in zip(axes[0], sets):
        g = I[I.set == sset]
        lim = max(5, float(np.ceil(max(g.delta_nf4.abs().max(), g.delta_bf16.abs().max()) / 5) * 5))
        ax.plot([-lim, lim], [-lim, lim], ls="--", color="#777777", lw=0.8, zorder=1)
        ax.axhline(0, color="#bbbbbb", lw=0.5, zorder=0); ax.axvline(0, color="#bbbbbb", lw=0.5, zorder=0)
        for _, r in g.iterrows():
            sig = r.p_holm < .05
            ax.scatter(r.delta_bf16, r.delta_nf4, s=34 if sig else 18, marker=MK[r.task], c=COL[r.model],
                       edgecolors="black" if sig else "#555555", linewidths=1.1 if sig else 0.3, zorder=3 if sig else 2)
        # labels of the significant cells: stacked to the right of each point with a minimum vertical gap (no overlap)
        sg = g[g.p_holm < .05].sort_values("delta_nf4")
        sep, prev, pos = 0.09 * lim, -np.inf, []
        for _, r in sg.iterrows():
            prev = max(r.delta_nf4, prev + sep); pos.append(prev)
        shift = max(0.0, (pos[-1] - 0.95 * lim) if pos else 0.0)
        for (_, r), yl in zip(sg.iterrows(), pos):
            ax.annotate(SHORTP[r.cond], (r.delta_bf16, r.delta_nf4), xytext=(r.delta_bf16 + 0.12 * lim, yl - shift),
                        textcoords="data", fontsize=6.3, va="center",
                        arrowprops=dict(arrowstyle="-", lw=0.4, color="#555555", shrinkA=0, shrinkB=2))
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
        ax.set_xlabel(r"$\Delta_{\mathrm{acc}}$ in bfloat16 (pp)"); ax.set_ylabel(r"$\Delta_{\mathrm{acc}}$ in NF4 (pp)")
        ax.set_title("discovery set" if sset == "disc" else "replication set", fontsize=9)
    h = [plt.Line2D([], [], ls="", marker="o", color=COL[m], label=NAME[m]) for m in CORE_IT if (I.model == m).any()]
    h += [plt.Line2D([], [], ls="", marker=MK[t], color="#888888", label=TASKN[t]) for t in MK if (I.task == t).any()]
    axes[0, -1].legend(handles=h, fontsize=6.5, loc="lower right", frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(F, "fig_interaction.pdf"), bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    for f in (fig_baseline, fig_heatmap, fig_forest, fig_tasks, fig_relation, fig_margin, fig_lens, fig_partial, fig_mech, fig_quadrant, fig_interaction):
        try:
            f(); print("ok", f.__name__)
        except Exception as e:
            print("FAIL", f.__name__, type(e).__name__, e)
