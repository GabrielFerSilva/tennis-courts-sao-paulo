# Experiments

One folder per run, with `config.json` (every argument), `history.csv` (one row per epoch),
`metrics.json`, `train.log` (progress bars removed) and, where it matters, `predictions.csv`
(P(court) per tile). `run_dir.txt` is the folder of the run on the training machine.

| Folder | Question | Runs |
|---|---|---|
| `label_noise_cutoff/` | Ignore likely mislabelled negatives above 0.90 or 0.99? | ResNet-18, 256 px, 2 cutoffs x 3 seeds |
| `model_comparison/` | Which architecture and input size? | 4 models x 256/512 px x 3 seeds, same split (São Paulo + Rio blocks). `part11_...` trains on São Paulo and tests on Rio |
| `rio_to_sp/` | Does a model trained only on Rio work on São Paulo? | ResNet-18, 256 px, 3 seeds. These built the first review plan |
| `final/` | Final model, and what the São Paulo state cities add | ConvNeXt-Tiny, 512 px: `rj_sp-state_*` (final) and `rj_only_*` (ablation), 3 seeds each |
| `hp_search/` | Can the final model be beaten: other hyperparameters, or SatlasPretrain aerial weights? | `queue.sh`; No: none of the 5 ConvNeXt variants is clearly better against the review, SatlasPretrain is worse (`review_evaluation.csv`) |
| `estimator_coverage/` | Does the 95 % interval of the count hold the truth 95 % of the time? | `scripts/simulate_coverage.py`, 500 repetitions per case |

`pipeline_demo/` is the log (`pipeline.log`) and the scored tiles (`sheet.jpg`) of
`scripts/run_pipeline.sh` with no imagery on disk: it downloads what it needs and ends with the
final estimate. The same demo had also passed on a fresh copy of the repository with a new
Python environment.
`full_mode_smoke_test.log` is the `full` mode on the training machine with the imagery already
there and one epoch on 200 tiles per split: it checks the steps, not the model.

## Final checkpoints

`final/rj_sp-state_seed*/best_fp16.pt` are the trained weights rounded to 16 bits, to fit in git.
`final/half_checkpoints.py` and `.log` show that this moves no probability by more than 0.0004.

## The queue scripts, and a failure

The `queue.sh` / `lane.sh` files are the scripts that launched the runs on the training machine
(paths are the ones of that machine).

- The first launch of the final runs put three ConvNeXt jobs on one 32 GB GPU and two kinds of
  failure followed: out of memory at startup and in the second epoch. The logs are in
  `final/failed_oom/`. They were rerun two at a time with the current `final/queue.sh`.
- `final/queue.log` shows `exit 0` for the jobs of that first launch although they failed: the
  script read `$?` after calling `date`, which reset it. The same line is in the older
  `model_comparison/queue.sh` and `label_noise_cutoff/lane.sh`, so **exit codes in those queue
  logs mean nothing**. A run succeeded if its folder has a `metrics.json`.
