# MTDShield baseline reproduction

Scripts for re-running and checking the original MTDShield evaluation. They run the simulator
from outside: no simulator file needs changing, and every run writes only inside its own folder
under `results/`.

For the full sequence, original code then corrected code, see
[../docs/mtdshield_running_guide.md](../docs/mtdshield_running_guide.md).

## Setup

See [environment/SETUP.md](environment/SETUP.md). The commands below run from this folder, with
`$PY` set to the environment's Python, for example in PowerShell:

```powershell
$PY = "C:\Users\salah\.venvs\mtdshield-py311\Scripts\python.exe"
cd reproduction
```

Check the environment first:

```powershell
& $PY -m pytest tests -q -p no:cacheprovider -W ignore --basetemp=C:/Users/salah/.venvs/pt
```

## Running the original code

Use the historical commit (`git switch --detach 5c0d8e5`), or `pilot/no-action-fix` with no
`--corrections`, which behaves the same. Do not use `main`: in this fork it holds Marc
Labouchardiere's later work, not the original code.

```powershell
# One trial as the stored results were produced: epsilon 1.0, so every action is random
& $PY scripts/run_eval.py --config faithful_interval200_150n --category compat_adapted_reproduction --seed 1 --epsilon 1.0 --timeout 560

# A batch, then a comparison with Ho's stored results for the same interval
& $PY scripts/run_batch.py --config faithful_interval200_150n --category compat_adapted_reproduction --epsilon 1.0 --trials 200 --start-seed 1001 --workers 9 --timeout 400
& $PY scripts/compare_history.py --config faithful_interval200_150n

# The model decides (epsilon 0). Action 0 stops the clock, so the run is stopped after 1,000 decisions at one time
& $PY scripts/run_eval.py --config faithful_interval200_150n --category diagnostic_greedy --seed 1 --epsilon 0 --timeout 480 --stall-limit 1000

# Greedy action of the saved model on every state recorded in the interval-200 batch (no simulation)
& $PY scripts/probe_saved_policy.py

# One line per run and an average per category
& $PY scripts/summarise_runs.py compat_adapted_reproduction --config faithful_interval200_150n
```

Configs for the other intervals are `faithful_interval100_150n` and `faithful_interval50_150n`.
Use a new `--start-seed` range to add trials to a category without repeating seeds.

## Running with the corrections (branch `pilot/no-action-fix`)

`--corrections` switches on the evaluation corrections from `mtdnetwork/mtdai/mtd_ai.py`:
`no_action_waits`, `register_once` and `bounded_override`. Use `all`, or a comma-separated subset.

```powershell
& $PY scripts/run_eval.py --config faithful_interval200_150n --category corrected_greedy --seed 1 --epsilon 0 --timeout 900 --corrections all
& $PY scripts/run_batch.py --config faithful_interval200_150n --category corrected_greedy --epsilon 0 --corrections all --trials 30 --start-seed 1001 --workers 9 --timeout 900
```

With the corrections on, a greedy run no longer stops the clock. The saved checkpoints were trained
without them, though, and still respond very little to their inputs, so these runs show how the old
models behave in the corrected loop. They are not a test of a properly trained controller; that is
what `experiments/pilot/` is for.

## Other checkpoints

`--model` (on both `run_eval.py` and `run_batch.py`) runs a different checkpoint, for example
`--model "../experiments/AI_model/models_will/main_network_risk (1).h5"`. The current code builds
5 static and 6 time-series inputs, and only 10 of the 120 saved checkpoints were saved with that
layout: the five in `models_will/new_models/all_features/` and the mtd_freq, overall_asr_avg, risk,
roa and time_since_last_mtd files in `models_will/`. The rest, including all of Tay's checkpoints in
`models_joo_kai/`, expect 8 + 3, 6 + 2 or 6 + 3 inputs. They run at epsilon 1.0, because the model is
never asked, but fail at the first greedy decision.

The configs only define the all-features input set, so a checkpoint trained on a single metric is
run with all 11 inputs filled in, not as it was trained.

## Categories

Each `--category` is a folder under `results/`. Results from different categories are never pooled.
Any lowercase name with letters, digits and underscores works; the ones used so far are:

| Category | Meaning |
|---|---|
| `diagnostic_smoke` | Small settings, execution checks only |
| `compat_adapted_reproduction` | Historical settings and epsilon 1.0 |
| `diagnostic_greedy` | Epsilon 0 on the original code |
| `corrected_greedy` | Epsilon 0 with the evaluation corrections |

`results/` is not tracked by git. The stored historical results in
`../experiments/experimental_data/results` are never written to.

## Run folders

Each run folder contains `manifest.json` (settings, model checksum, commit, how the run ended),
`result.json` (metrics), `decision_trace.jsonl` (each decision: time, random or greedy, action,
Q-values), `heartbeat.json`, process logs, and `cwd/` (simulator scratch files).

Exit status 42 with `termination_reason: stall_detected` means the stall limit stopped a run that
kept deciding at the same simulated time.

## Compatibility adapter

The December 2024 merge (`5c0d8e5`) dropped two arguments, `custom_strategies` and
`static_degrade_factor`, that `mtd_ai_simulation` used to pass to `execute_ai_model`. `run_eval.py`
passes them again, as the code that produced the stored results did. Every manifest records this
under `compatibility_adaptations`.

## Layout

`environment/` versions and setup. `configs/` experiment settings. `scripts/` runners and comparison.
`tests/` tests that pin the original behaviour. `manifests/` checksums and inventories. `reports/`
findings; start with [reports/baseline_reproduction.md](reports/baseline_reproduction.md).
