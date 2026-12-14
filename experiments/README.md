# Experiments of the journal version (v3)

Code, frozen prompts, item-level outputs, and analysis files of the paper "Sensitivity Is Not Fragility: Decomposing
Prompt Effects in Instruction-Tuned and Base Language Models". All numbers, tables, and figures of the paper and its
supplementary material come from this folder. All models were run on one system (NVIDIA GB10, Python 3.12.15,
torch 2.8.0, transformers 5.18.0, bitsandbytes 0.50.2).

## Contents

| Path | Content |
|---|---|
| `items_v3.json.xz` | Frozen items and prompts: 850 discovery items (300 MultiNLI, 250 BBH date understanding, 300 ARC-Challenge), 2,072 replication items (1,200 MultiNLI, 872 ARC-Challenge), and the format-matched MultiNLI variant |
| `items_pool_v3.json.xz` | Frozen prompts of the instruction pool (ten instructions per task) |
| `results/<model>/<run>/` | Item-level outputs, one JSON record per item and condition (`*.jsonl.xz`), and run metadata (`meta.json`: checkpoint revision, software versions, label forms) |
| `analysis/` | Outputs of the analysis scripts. `facts.md` lists the numbers of the paper by section; `tables/` holds the LaTeX tables; `checks/` holds robustness checks |
| `figures/` | Figures of the paper |
| `old_outputs/` | Semantic distances (three sentence encoders) and token edit distances of the edits |
| `scripts/` | Inference, analysis, table, and figure scripts |
| `scripts_old/` | Four scripts of the earlier extension study that are still needed (instruction pool, edit distances) |
| `SHA256SUMS_outputs.txt` | Checksums of the uncompressed item files and outputs |

The logit-lens arrays (`results/*/*/*_lens.npz`, about 430 MB) are only in the Zenodo archive
(https://doi.org/10.5281/zenodo.24721938). The curves computed from them are in `analysis/lens_curves.csv`.

Run names: `bf16`, `nf4` (NF4 weights, float16 compute), `nf4_bf16` (NF4 weights, bfloat16 compute),
`nf4_bf16_p_*` (partial quantization: layer quarters `q0` to `q3`, attention or MLP projections), `fp16`, `fp4`,
`int8`, `awq`, `gptq`, `*_cue` (base models with an answer cue), `*_nosys` (without the default system block), and
`*_pool` (instruction pool). File names: `<task>_<set>` with the sets `disc` and `rep`, plus `_mask`
(instruction-position and attention-mask conditions) and `_free` (free-form generation).

Main fields: `idx`, `cond`, `gold`; `pred`, `correct`, `margin` (primary scoring over all label forms); `pred_bare`,
`correct_bare`, `margin_bare` (plain letters only); `lp_any`, `lp_bare`, `lp_paren` (label log probabilities);
`mass_any` (probability on the answer letters); `ent` (entropy of the next token); `top` (ten most probable tokens);
`drift` (hidden-state drift per layer); `cf` (content-free scores).

## Reproduce the analysis (CPU)

```bash
pip install -r requirements.txt
python unpack.py            # decompresses *.xz in place and verifies the checksums
cd scripts
for s in core items extra rel base mech pos; do python an_v3_$s.py; done
python tab_v3.py; python fig_v3.py; python facts_v3.py
```

A full rerun of these commands from the released files gives the same LaTeX tables, and all shared values agree up to
floating-point rounding. Some files get additional rows (mainly OLMo 2-7B in `cells.csv` and `baseline_fit.csv`, and the
further models in `controls.csv`), because the released versions were written before those runs were finished. The
tables of the paper do not use these rows.

The `an_v3_repcheck.py`, `an_v3_r5check.py` to `an_v3_r9check.py`, and `an_v3_r12check.py` scripts write the files in
`analysis/checks/`. `an_v3_r12check.py` repeats the 15-model analyses with Qwen 2.5 0.5B and 1.5B Instruct added.
Where two checks cover the same quantity, the later one is final. `an_v3_mech.py` needs the logit-lens arrays.
`an_v3_meta.py`, `an_v3_r7prov.py`, and `an_v3_r7prov_cast.py` need the model checkpoints in the local Hugging Face
cache. The comparison with the earlier, independent implementation (`an_v3_r8check.py`) needs the outputs of version
2.3 of the Zenodo record (https://doi.org/10.5281/zenodo.24943768) in `old/results_ext/`.

## Run the models (GPU)

`scripts/jobs.txt` lists the command of every run. The main scripts are `run_v3.py` (letter scoring), `run_v3_mask.py`
(instruction position and attention masks), and `run_v3_free.py` (free-form generation). `v3items.py` and
`v3pool_items.py` built the item files; to run them again, `hcnlp_experiment_data/` of this repository must be in the
working folder. The exact package versions are in `scripts/freeze_main.txt`. By default, the scripts use the folder that contains `scripts/` as the working
folder; set `V3HOME` to change it.

In this release, only the folder names, the paths, and a few comments of the scripts differ from the files that were run.
Short smoke-test runs, which no analysis uses, are not included.

## Licence

The code and the outputs are released under CC BY 4.0, as on Zenodo. The benchmark texts in the item files remain
under the licences of MultiNLI, BIG-Bench Hard, and ARC.
