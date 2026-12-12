# Does casting the bfloat16 checkpoints to float16 (as from_pretrained(dtype=float16) does) change any weight value?
import torch, glob, os, collections
from safetensors import safe_open
from huggingface_hub import snapshot_download
torch.set_num_threads(4)
for repo in ["unsloth/Meta-Llama-3.1-8B-Instruct", "google/gemma-2-9b-it"]:
    p = snapshot_download(repo, local_files_only=True)
    tot = changed = small = big = 0; per = collections.Counter(); maxabs = 0.0
    for f in sorted(glob.glob(os.path.join(p, "*.safetensors"))):
        with safe_open(f, framework="pt") as fh:
            for k in fh.keys():
                t = fh.get_tensor(k); assert t.dtype == torch.bfloat16, (k, t.dtype)
                flat = t.reshape(-1)
                for s in range(0, flat.numel(), 1 << 25):
                    c = flat[s:s + (1 << 25)]
                    x = c.float(); y = c.to(torch.float16).float()
                    d = x != y; nd = int(d.sum())
                    tot += x.numel(); changed += nd; per[k] += nd
                    if nd: maxabs = max(maxabs, float((x - y).abs().max()))
                    ax = x.abs(); small += int(((ax > 0) & (ax < 2 ** -17)).sum()); big += int((ax > 65504).sum())
                del t, flat
    print(repo, "elements", tot, "changed", changed, "share %.3e" % (changed / tot), "max_abs_change %.3e" % maxabs,
          "nonzero_below_2^-17", small, "above_fp16_max", big)
    print("   tensors with changes:", sum(1 for v in per.values() if v), "top:", per.most_common(3))
