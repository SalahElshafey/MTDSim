# Running MTDShield: original code and corrected code

This guide runs the saved MTDShield checkpoint four ways and compares them. The same seeds are used
in every condition, so each comparison starts from the same networks.

| | Random actions (ε = 1) | Model decides (ε = 0) |
|---|---|---|
| **Original code** | A: how the stored results were produced | B: the clock stops at time 0 |
| **Corrected code** | C: random, with the corrected loop | D: the model, with the corrected loop |

Original and corrected code are the same branch (`pilot/no-action-fix`). The corrections are off
unless `--corrections all` is given, and `reproduction/tests` checks that the code then behaves
exactly like the original. To run the untouched original instead, use commit `5c0d8e5`
(`git switch --detach 5c0d8e5`) for A and B. Do **not** use `main`: in this fork, `main` is Marc
Labouchardiere's dissertation repository (forked from `marc-la/MTDSim`), whose simulator was restructured and repaired.

## 1. One-time setup

The environment is described in [reproduction/environment/SETUP.md](../reproduction/environment/SETUP.md)
(Python 3.11, TensorFlow 2.17.1, Keras 3.5.0, CPU only). In PowerShell:

```powershell
$PY = "C:\Users\salah\.venvs\mtdshield-py311\Scripts\python.exe"
cd <repository root>
git switch pilot/no-action-fix
```

## 2. Check the code

```powershell
& $PY -m pytest experiments/pilot/tests -q -p no:cacheprovider -W ignore --basetemp=C:/Users/salah/.venvs/pt_pilot
cd reproduction
& $PY -m pytest tests -q -p no:cacheprovider -W ignore --basetemp=C:/Users/salah/.venvs/pt
```

Expected: 19 passed, then 35 passed. The first suite checks the corrections; the second checks that
the original behaviour is unchanged when they are off.

## 3. Quick comparison (25 hosts, a few minutes)

Still in `reproduction/`:

```powershell
$C = "--config", "smoke_25n_h1000", "--trials", "5", "--start-seed", "1", "--workers", "5", "--timeout", "300"

# Original code
& $PY scripts/run_batch.py @C --category cmp_old_random --epsilon 1.0                                      # A
& $PY scripts/run_batch.py @C --category cmp_old_greedy --epsilon 0 --stall-limit 1000                     # B

# Corrected code
& $PY scripts/run_batch.py @C --category cmp_new_random --epsilon 1.0 --corrections all                    # C
& $PY scripts/run_batch.py @C --category cmp_new_greedy --epsilon 0 --corrections all --stall-limit 1000   # D

& $PY scripts/summarise_runs.py cmp_old_random cmp_old_greedy cmp_new_random cmp_new_greedy --config smoke_25n_h1000
```

B reports every trial as a failure with `stall_detected`. That is the expected result: the run was
stopped because the clock never moved.

## 4. Full-size comparison (150 hosts, run length 15,000, interval 200)

These are the settings of the stored results. Each greedy trial on the original code stops after
about four minutes; the others take longer. Run the four sets one after another.

```powershell
$C = "--config", "faithful_interval200_150n", "--trials", "10", "--start-seed", "1", "--workers", "9", "--timeout", "1200"

& $PY scripts/run_batch.py @C --category cmp_old_random --epsilon 1.0                                      # A
& $PY scripts/run_batch.py @C --category cmp_old_greedy --epsilon 0 --stall-limit 1000                     # B
& $PY scripts/run_batch.py @C --category cmp_new_random --epsilon 1.0 --corrections all                    # C
& $PY scripts/run_batch.py @C --category cmp_new_greedy --epsilon 0 --corrections all --stall-limit 1000   # D

& $PY scripts/summarise_runs.py cmp_old_random cmp_old_greedy cmp_new_random cmp_new_greedy --config faithful_interval200_150n
```

## 5. Reading the summary

| Column | Meaning |
|---|---|
| status | `simulation_returned`: finished normally. `stall_detected`: stopped because every decision happened at the same simulated time |
| time | Simulated time reached; 0 means the clock never moved |
| decisions | Decisions the controller made. With the corrections there is one per interval |
| actions | Share of decisions for each action: 0 = no MTD, 1 = complete topology shuffle, 2 = IP shuffle, 3 = OS diversity, 4 = service diversity |
| MTDs | MTD operations actually executed, including forced deployments after 2,000 time units without one |
| hosts compromised | Hosts the attacker compromised; lower means a better defence |

What each comparison shows:

- **A vs B:** in the original code, letting the model decide stops the simulation at time 0.
- **B vs D:** the corrections let the same model run to the end. If the model still chooses action 0
  at every decision, the run finishes but the model never deploys an MTD itself.
- **A vs C:** in the original loop, a random "no action" was redrawn at the same time; with the
  corrections there is exactly one decision per interval.
- **C vs D:** model against random in the corrected loop. This is the comparison that says whether
  the saved model defends better than chance.

## 6. Retraining with the corrections (the pilot)

The saved checkpoints were trained without the corrections and barely respond to their inputs, so
the comparisons above test the corrected loop, not a properly trained controller. Retraining is the
pilot in [experiments/pilot/README.md](../experiments/pilot/README.md); it needs the settings in
`pilot_config.json` to be approved first.

```powershell
cd <repository root>
& $PY experiments/pilot/run_pilot.py smoke
& $PY experiments/pilot/run_pilot.py train --seed 1        # then 2 and 3
& $PY experiments/pilot/run_pilot.py evaluate --seed 1     # then 2 and 3
& $PY experiments/pilot/run_pilot.py summarise
```

## Notes

- Run outputs go to `reproduction/results/<category>/` and `experiments/pilot/output/`; neither is
  tracked by git.
- Never use `git add -A` or `git add .` in this repository on Windows. Several stored result files
  have paths longer than Windows allows, so git sees them as missing and would record their deletion.
  Add files by name.
