"""Decompress all *.xz files next to the compressed files and verify them against SHA256SUMS_outputs.txt."""
import hashlib, lzma, os
root = os.path.dirname(os.path.abspath(__file__)); bad = missing = n = 0
for line in open(os.path.join(root, "SHA256SUMS_outputs.txt")):
    want, path = line.rstrip("\n").split("  ", 1)
    full = os.path.join(root, path)
    if not os.path.exists(full) and os.path.exists(full + ".xz"):
        with lzma.open(full + ".xz") as f, open(full, "wb") as g:
            g.write(f.read())
    if not os.path.exists(full):
        missing += 1        # logit-lens arrays are only in the Zenodo archive
        continue
    n += 1
    if hashlib.sha256(open(full, "rb").read()).hexdigest() != want:
        bad += 1; print("checksum differs:", path)
print(f"{n} files verified, {bad} with a different checksum, {missing} not present")
