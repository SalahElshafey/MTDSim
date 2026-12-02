# No-operation investigation

**Status: confirmed by execution.** Selecting action 0 does not advance simulated time. Under a
greedy policy that keeps selecting action 0, evaluation never terminates.

## Root cause

The defender process in `mtdnetwork/operation/mtd_ai_operation.py` (`_mtd_trigger_action`, lines
74-138) is a `while True` SimPy generator. Its only `yield` that lets time pass is at line 137,
inside the `if action > 0:` block that starts at line 104. For action 0, the loop immediately
repeats without yielding. Training has the same structure in
`mtdnetwork/operation/mtd_ai_training.py` (lines 101 and 130).

SimPy is cooperative. While the generator refuses to yield:

- simulated time stays fixed
- the attacker process cannot run, so attacks cannot progress
- the termination check at the top of the loop can never become true
- the `static_degrade_factor` forced action can never fire, because it compares elapsed simulated time

## Minimal reproduction

`tests/test_historical_defects.py::test_no_operation_does_not_advance_simulated_time` drives the
real `MTDAIOperation` and `TimeNetwork` with a scripted Q-network that always prefers action 0.
After 50 decisions, simulated time is still 0 and no MTD has run.

Real-checkpoint evidence, all using epsilon 0 and the saved `all_features` model:

| Run | Network | Limit | Decisions | Actions | Final simulated time | Outcome |
|---|---|---|---:|---|---:|---|
| `results/diagnostic_greedy/smoke_25n_h1000__eps0.0__seed1__20261111T052228Z` | 25 nodes | 150 s wall clock | 1,500 by last heartbeat | all 0 | 0.0 | killed by timeout |
| `results/diagnostic_greedy/smoke_25n_h1000__eps0.0__seed2__20261111T052228Z` | 25 nodes | 1,000 same-time decisions | 1,001 | all 0 | 0.0 | stall detected |
| `results/diagnostic_greedy/faithful_interval200_150n__eps0.0__seed1__20261111T052228Z` | 150 nodes | 1,000 same-time decisions | 1,001 | all 0 | 0.0 | stall detected |

## Expected and actual behaviour

- Expected: "no action" means the defender waits and the simulation continues.
- Actual: "no action" redraws an action at the same instant. At epsilon 1.0, a redraw eventually
  selects an MTD. At epsilon 0, a deterministic model repeats the same choice forever.

## Effect on historical experiments

- Trials run at epsilon 1.0 completed because random redraws end the loop.
- The controller cannot delay a deployment. The MTD trigger interval is set by the timer after each
  positive action, so MTD frequency cannot be a learned behaviour.
- `_mtd_execute_action` trains only on completed positive actions, so action 0 receives no training
  transition.

## Proposed minimal correction (not applied)

Yield the normal trigger interval when action 0 is chosen, and in training record that wait as a
transition. It should be implemented on a separate branch and compared with the original. This
changes the environment's dynamics, so it is a scientific change, not only a bug fix.

A stall limit in `run_eval.py` is a diagnostic workaround that ends a hung run. It is not a fix.
