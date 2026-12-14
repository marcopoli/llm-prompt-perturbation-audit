# Sensitivity Is Not Fragility: code and data

Code, prompts, and item-level outputs for the paper "Sensitivity Is Not Fragility: Decomposing Prompt Effects in
Instruction-Tuned and Base Language Models".

| Folder | Content |
|---|---|
| [`experiments/`](experiments/README.md) | **The experiments reported in the paper** (23 models, bfloat16 and NF4, discovery and replication items): start here |
| [`supplementary_material.pdf`](supplementary_material.pdf) | Supplementary material of the paper (Appendices A to E) |
| `experiments_extension/` | First part of an earlier extension study, superseded by `experiments/`. The complete version is in [version 2.3 of the Zenodo record](https://doi.org/10.5281/zenodo.24943768) |
| `hcnlp_experiment_data/`, `hcnlp-v7.ipynb`, `metrics_full.xlsx`, `analysis_summary.xlsx` | Original course project: first experiment and cached prompts |

Permanent archive: https://doi.org/10.5281/zenodo.24721938 (always resolves to the latest version).
Version 3.1 of the archive uses the same folder names as this repository: `experiments.zip` holds `experiments/` with the
logit-lens arrays, `experiments_extension.zip` holds the complete extension study, and `original_experiment.zip` holds the
files of the original course project.
