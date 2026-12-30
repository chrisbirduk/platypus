# Colab

`platypus_gpu.ipynb` is the single parameterized notebook for all GPU runs and continual-learning baselines:

1. Set `PRESET`, `SEED`, `BRANCH`, and any `CONTROLS` in Cell 1 (defaults to `cg27a_kra201b_hj_pass1.env`, seed 5, `FNTIME = False`).
2. Run all. The notebook mounts Drive, clones/updates the repo, downloads the DocRED distant set once (SHA-256 verified), runs `scripts/run_gpu.sh`, and prints the readout summary.
3. Run logs, manifests, and readouts are saved under `MyDrive/platypus/runs/`, and the Pile cache under `MyDrive/platypus/pile_cache/`.

Available presets in `configs/presets/`:
- `cg27a_kra201b_hj_pass1.env` — full `kra201b` run with all readouts
- `kra201b_bench_pass1.env` — fast multi-seed benchmark (`diag_level=0`, identical training)
- `baseline_plain_pass1.env`, `baseline_ewc_pass1.env`, `baseline_er_pass1.env`, `baseline_adapter_pass1.env` — matched continual-learning baselines on the same trunk and schedule

Historical pre-refactor notebooks and presets are archived in git at tag `archive/pre-refactor-kra201b`.
