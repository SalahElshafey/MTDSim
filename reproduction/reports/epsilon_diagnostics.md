# Epsilon diagnostics

Checkpoint: `new_models/all_features/main_network_all_features.h5`. All results below were observed in
execution. Synthetic checks are in `tests/test_action_selection.py`, and full simulations ran in
separate processes with wall-clock timeouts.

## How epsilon is used

`choose_action` draws `np.random.rand()`. If the draw is `<= epsilon` it returns
`random.randrange(action_size)` and never calls the model. Otherwise it returns the model's argmax.

## Comparison

| Property | Epsilon 1.0 | Epsilon 0.0 |
|---|---|---|
| Action-selection mechanism | Random branch on every decision across all 321 completed trials. Synthetic test: 500 decisions, 0 model calls | Greedy branch on every decision. Synthetic test: 200 decisions, 200 model calls, always the argmax |
| Uses learned Q-values | No | Yes |
| Simulation time progresses | Yes, to the 15,000 horizon | No, 0.0 at every decision |
| Episode terminates | Yes, 321 of 321 | No. Stopped by the stall limit (2 runs) or killed by timeout (1 run) |
| Problems observed | The trained model plays no part in the actions | Action 0 selected 1,001 of 1,001 times (150-node and 25-node stall runs), and 1,500 of 1,500 by the last heartbeat before the timeout kill |

Run folders are listed in `no_op_investigation.md`.

## What the saved policy would do

`scripts/probe_saved_policy.py` evaluated the checkpoint on the 7,886 states recorded during the 201
interval-200 trials (`manifests/observed_state_probe.json`).

| Measure | Value |
|---|---|
| Greedy action 0 (no operation) | 7,886 of 7,886 (100%) |
| Greedy actions 1-4 | 0 |
| Largest absolute Q-value | 139,151,040 |

The states come from a random policy, so this describes the checkpoint on those states and not
necessarily every state. Two parts of the code make this outcome plausible, although this explanation
was not tested separately: the replay memory only receives transitions from completed positive
actions, so the action 0 output is never given a training target, and inputs are raw and unscaled.

## Did the historical results use random or learned action selection?

The evidence points to random selection:

1. `mtd_ai_simulation` passes no epsilon and `execute_ai_model` defaults to 1.0, in all 12 of the 14 origin branches that contain the evaluation code (the other two have none).
2. `run_trials.py` sets `epsilon = 1.0`, and `Experiment` stores it but never uses it.
3. This checkpoint at epsilon 0 hangs at time 0, so it could not have produced completed trials through
   this code.
4. Trials at epsilon 1.0 closely match the stored results (`baseline_reproduction.md`).

This does not prove it. Uncommitted local changes at the time cannot be ruled out, and the checkpoint
files for other experiments were not tested. Dr Hong or the original authors may be able to confirm.
