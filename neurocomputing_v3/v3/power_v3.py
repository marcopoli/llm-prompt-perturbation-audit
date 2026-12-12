"""Sample sizes for the exact two-sided McNemar (binomial) test: smallest number of discordant pairs that gives
80% power for a discordant split pi (share of discordant pairs in one direction), at alpha = 0.05 and at the most
stringent Holm threshold of an 81-test family (0.05/81); items needed for a given discordance rate d, and the
corresponding accuracy change delta = (2 pi - 1) d."""
import os
import numpy as np
from scipy.stats import binom


def power(n, pi, alpha):
    k = np.arange(n + 1)
    pv = np.minimum(1, 2 * np.minimum(binom.cdf(k, n, .5), binom.sf(k - 1, n, .5)))   # exact two-sided p
    rej = pv <= alpha
    return float(binom.pmf(k[rej], n, pi).sum())


def nmin(pi, alpha, target=.8, nmax=5000):
    for n in range(5, nmax):
        if power(n, pi, alpha) >= target:
            return n
    return None


rows = []
for pi in (0.60, 0.65, 0.70, 0.75, 0.80, 0.90):
    a = nmin(pi, .05); b = nmin(pi, .05 / 81)
    rows.append((pi, a, b))
    print(f"pi={pi:.2f}: n_disc(alpha=.05)={a}, n_disc(alpha=.05/81)={b}; "
          + "; ".join(f"d={d:.2f}: delta={100*(2*pi-1)*d:.1f}pp needs n={int(np.ceil(b/d))}" for d in (0.05, 0.10, 0.20)))
print("power at n_disc=20, alpha=.05:", {pi: round(power(20, pi, .05), 3) for pi in (0.7, 0.8)})


def latex(path):
    L = ["\\begin{table}[!htb]", "\\centering", "\\small",
         "\\caption{Sample sizes for a paired prompt comparison with the exact McNemar test at 80\\% power. $\\pi$: share "
         "of the discordant items that change in the same direction; $n_{\\mathrm{disc}}$: discordant items needed at "
         "$\\alpha=0.05$ and at the strictest Holm threshold of an 81-test family ($0.05/81$); last three columns: items "
         "needed at the Holm threshold when a share $d$ of the items is discordant, with the implied "
         "$\\Delta_{\\mathrm{acc}}=(2\\pi-1)\\,d$ in parentheses.}\\label{tab:power}",
         "\\begin{tabular}{@{}rrrrrr@{}}", "\\toprule",
         "$\\pi$ & $n_{\\mathrm{disc}}$ ($\\alpha=0.05$) & $n_{\\mathrm{disc}}$ (Holm, 81) & $d=0.05$ & $d=0.10$ & $d=0.20$ \\\\",
         "\\midrule"]
    for pi, a, b in rows:
        cells = [f"{int(np.ceil(b / d)):,} ({100 * (2 * pi - 1) * d:.1f})".replace(",", "{,}") for d in (0.05, 0.10, 0.20)]
        L.append(f"{pi:.2f} & {a} & {b} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(path, "w").write("\n".join(L) + "\n")


latex(os.path.join(os.environ.get("V3HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "analysis_v3", "power_table.tex"))
