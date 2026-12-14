"""CPU test of the base-model label-form mask (no model weights): builds the variants for base tokenizers, applies
mask_for to real prompt endings, and checks label_scores against a manual computation."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import run_v3 as R
from transformers import AutoTokenizer
items = json.load(open(os.path.join(os.environ.get("V3HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "items_v3.json")))["tasks"]
it_m, it_a = items["mnli"][0], items["arc"][0]
for hf in ("unsloth/Meta-Llama-3.1-8B", "google/gemma-2-9b"):
    for mode in ("std", "cue"):
        sc = R.V3Scorer.__new__(R.V3Scorer)
        sc.tok = AutoTokenizer.from_pretrained(hf); sc.mtype = "base"; sc.mode = mode; sc.dropped = []; sc.hf = hf
        sc._variants()
        for name, it, c in (("mnli/baseline", it_m, "baseline"), ("mnli/struct_first", it_m, "struct_inst_first"),
                            ("arc/baseline", it_a, "baseline")):
            m = sc.mask_for(it["prompts"][c])
            kept = [v for v, ok in zip(sc.vstr["A"], m["A"]) if ok]
            print(f"{hf.split('/')[1]:16s} {mode:3s} {name:18s} end={it['prompts'][c][-14:]!r:18s} kept A forms: {kept}")
        # label_scores with random log probs: masked result must equal manual logsumexp over the kept forms
        rng = np.random.default_rng(0)
        A = rng.normal(-5, 2, size=(1, len(sc.first_ids))); Bs = [rng.normal(-3, 1, size=(1, len(x))) for x in sc.sec_ids]
        m = sc.mask_for(it_m["prompts"]["baseline"])
        got = sc.label_scores((A, Bs), 0, ["A", "B", "C"], m)
        for L in ("A", "B", "C"):
            vals = [A[0, i1] if k < 0 else A[0, i1] + Bs[k][0, i2] for j, (kd, i1, k, i2) in enumerate(sc.plan[L]) if m[L][j]]
            assert abs(got[L][2] - np.logaddexp.reduce(vals)) < 1e-9
        full = sc.label_scores((A, Bs), 0, ["A"], None)
        print("   label_scores mask check ok; unmasked A total", round(full["A"][2], 4), "masked", round(got["A"][2], 4))
# lens mask: random per-token log probs, compare lens_combine with a manual sum over the valid one-token bare forms
for hf in ("unsloth/Meta-Llama-3.1-8B", "google/gemma-2-9b"):
    sc = R.V3Scorer.__new__(R.V3Scorer)
    sc.tok = AutoTokenizer.from_pretrained(hf); sc.mtype = "base"; sc.mode = "std"; sc.dropped = []; sc.hf = hf
    sc._variants()
    rng = np.random.default_rng(1)
    g = rng.normal(-6, 2, size=(3, 4, len(sc.lens_ids)))
    vs = [sc.mask_for(it_m["prompts"]["baseline"]), None, sc.mask_for(it_a["prompts"]["baseline"])]
    out = sc.lens_combine(g, vs)
    for r, v in enumerate(vs):
        for li, (L, cols) in enumerate(zip(R.LETTERS, sc.lens_cols)):
            keep = [c for c, j in zip(cols, sc.bare1_j[L]) if v is None or v[L][j]] or cols
            assert np.allclose(out[r, :, li], np.logaddexp.reduce(g[r][:, keep], axis=-1))
    full = sc.lens_combine(g, None)
    print(hf.split("/")[1], "lens mask check ok; tokens per letter", [len(c) for c in sc.lens_cols],
          "| row0 A masked vs full", round(out[0, -1, 0], 3), round(full[0, -1, 0], 3))
