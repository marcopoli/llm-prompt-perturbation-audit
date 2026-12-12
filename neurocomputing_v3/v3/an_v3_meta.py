"""Model metadata of the v3 rerun for the model table (run on the GPU machine; reads only local files, no network).

For every model directory in results_v3: Hugging Face repository, revision(s), model type, attention
implementation, runs (format directories), dropped label variants, openers, system-role support, logit-lens
self-check per run, number of quantized linear layers per run, and the parameter count read from the
safetensors headers of the cached snapshot, each tensor once: the files of model.safetensors.index.json if
it exists (not for the pre-quantized AWQ/GPTQ checkpoints).
Output: analysis_v3/models_meta.json
"""
import glob, json, os, re, struct
import numpy as np

HOME = os.environ.get("V3HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(HOME, "results_v3"); OUTD = os.path.join(HOME, "analysis_v3")
HUB = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")


def norm_rev(repo, rev):
    """Runs started before the refs/main fix logged 'unknown (...)' with the commit inside the message."""
    if re.fullmatch(r"[0-9a-f]{40}", rev):
        return rev
    hit = re.search(r"commit ([0-9a-f]{40})", rev)
    if hit:
        return hit.group(1)
    ref = os.path.join(HUB, "models--" + repo.replace("/", "--"), "refs", "main")
    return open(ref).read().strip() if os.path.exists(ref) else rev


def n_params(repo, rev):
    snap = os.path.join(HUB, "models--" + repo.replace("/", "--"), "snapshots", rev)
    idx = os.path.join(snap, "model.safetensors.index.json")
    if os.path.exists(idx):      # count only the files of the index (Mistral also ships a consolidated copy)
        files = sorted({os.path.join(snap, f) for f in json.load(open(idx))["weight_map"].values()})
    else:
        files = sorted(glob.glob(os.path.join(snap, "*.safetensors")))
        if len(files) > 1:
            files = [f for f in files if not os.path.basename(f).startswith("consolidated")] or files
    if not files:
        return None
    tot = 0
    for fn in files:
        with open(fn, "rb") as f:
            h = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        tot += sum(int(np.prod(v["shape"])) for k, v in h.items() if k != "__metadata__")
    return tot


def main():
    out = {}
    for mf in sorted(glob.glob(os.path.join(RES, "*", "*", "meta.json"))):
        key, run = mf.split(os.sep)[-3:-1]
        if run.endswith("_pilot") or "test" in run:
            continue
        m = json.load(open(mf))
        m["revision"] = norm_rev(m["hf"], m["revision"])
        r = out.setdefault(key, dict(hf=m["hf"], type=m["type"], revisions=[], attn=set(), runs={}, dropped=set(),
                                     openers=set(), has_system_role=m.get("has_system_role")))
        if m["revision"] not in r["revisions"]:
            r["revisions"].append(m["revision"])
        r["attn"].add(m.get("attn")); r["dropped"].update(map(str, m.get("dropped", [])))
        r["openers"].update(m.get("openers", []))
        r["runs"][run] = dict(fmt=m["fmt"], mode=m.get("mode"), lens_err=m.get("lens_err"),
                              quantized_linear=m.get("quantized_linear"), linear_classes=m.get("linear_classes"),
                              started=m.get("started"))
    for key, r in out.items():
        r["attn"] = sorted(map(str, r["attn"])); r["dropped"] = sorted(r["dropped"]); r["openers"] = sorted(r["openers"])
        q = "awq" in key or "gptq" in key
        r["params"] = None if q or len(r["revisions"]) != 1 else n_params(r["hf"], r["revisions"][0])
    json.dump(out, open(os.path.join(OUTD, "models_meta.json"), "w"), indent=1)
    for key, r in out.items():
        p = f"{r['params'] / 1e9:.2f}B" if r["params"] else "-"
        print(f"{key:20s} {r['hf']:52s} rev={','.join(x[:10] for x in r['revisions'])} params={p} attn={r['attn']} "
              f"dropped={r['dropped']} runs={sorted(r['runs'])}")


if __name__ == "__main__":
    main()
