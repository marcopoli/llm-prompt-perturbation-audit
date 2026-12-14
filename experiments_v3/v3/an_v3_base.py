"""Per-cell results of the three core base models with and without the answer cue (discovery set).
Writes analysis_v3/base_cue_cells.csv: one row per model, format, cue, task, and edit, with the Holm correction over
the 27 tests (3 tasks x 9 edits) of one model, format, and cue setting, as in an_v3_rel.per_model_tests."""
import os
import pandas as pd
from an_v3_rel import per_model_tests
from an_v3_core import OUTD, CORE_BASE

rows = []
for m in CORE_BASE:
    for fmt in ("bf16", "nf4"):
        for tag in ("", "_cue"):
            R = per_model_tests(m, fmt, tag)
            if len(R) == 27:
                rows.append(R.assign(model=m, fmt=fmt, cue=bool(tag)))
D = pd.concat(rows, ignore_index=True)
D.to_csv(os.path.join(OUTD, "base_cue_cells.csv"), index=False)
print(len(D), "rows;", D.groupby(["model", "fmt", "cue"]).apply(lambda g: int((g.p_holm < .05).sum())).to_dict())
