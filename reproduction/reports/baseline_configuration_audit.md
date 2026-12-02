# Baseline configuration audit

## The 100-node and 150-node question

Both numbers are real but describe different stages.

| Stage | Nodes | Horizon | Source | Confidence |
|---|---:|---:|---|---|
| Training | 100 | 5,000 | `experiments/training_will.py` at `602b9ff`, the commit that stored the final `all_features` checkpoints | Script present at that commit, but no run log links it to these exact files |
| Training, per Ho's report | 150 | 15,000 | Ho report Tables 1-2, which do not separate training from evaluation | Conflicts with the script |
| Evaluation | 150 | 15,000 | `experiments/run_trials.py` at `602b9ff` and `eadc38d`; Ho report Tables 6-8 | High |

Training settings for the saved checkpoints therefore remain uncertain. Evaluation settings are
well supported. No retraining was done, so this uncertainty does not affect the reproduction runs.

## Which stored results match this code

| Result set | Commit | Metric formula | Usable as target |
|---|---|---|---|
| `final_trials/mtd_interval_{50,100,200}/all_features_*/` | `eadc38d`, `bc180c6`, `0cda8e8` (October-December 2024) | Matches the current evaluator: HCR divides by the checkpoint, column `total_number_of_ports` | **Yes** |
| `overall_trials/all_features/` | `2fdcede` (September 2024) | Older: HCR divides by total hosts, `time_to_compromise` differs, column `exposed_endpoints` | **No.** Different metric code and different checkpoint files |

`overall_trials` was named as the starting point, but it predates the final checkpoints and uses
different formulas, so comparing against it would be invalid.

The code changed slightly between the result commits and the current commit. `git diff eadc38d
5c0d8e5` shows changes to the forwarded arguments, log prints and a security-metric counter. None
alters dynamics, apart from dropping the forwarded arguments, which the harness restores.

## Evaluation configuration used

| Setting | Value | Source |
|---|---|---|
| Checkpoint | `new_models/all_features/main_network_all_features.h5` | `Experiment.model_path`; five-action any-MTD model |
| Nodes | 150 | `run_trials.py` |
| Horizon | 15,000 | `run_trials.py` |
| MTD interval | 200, 100, 50 (separately labelled) | Stored folder names, Ho Table 6 |
| Strategy order | Topology, IP, OS, Service | `Experiment` default |
| Static degrade factor | 2,000 | `Experiment` default |
| Attacker sensitivity | 1 | Default; not forwarded at result commits |
| Epsilon | 1.0 | `execute_ai_model` default |
| Checkpoints | 0.05 to 0.25 | `mtd_ai_simulation` |
| Network size label | 150 | Column value; does not change the network |
| Attacker | `Adversary`, threshold 10 | `execute_ai_model` |
| Seed | Unseeded historically; recorded per run here | Stored CSVs contain none |

Configuration files are in `configs/`. `diagnostic_training_scale_100n.json` is a separately labelled
training-scale setting with no stored results to compare against, and it must not be merged with
the 150-node results.

## Unknown

Exact historical seeds, machine, Python and TensorFlow versions, and any uncommitted local edits at
the time the runs were made.
