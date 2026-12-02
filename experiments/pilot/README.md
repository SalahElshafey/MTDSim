# MTDShield pilot

Trains the MTDShield DDQN with the corrections switched on, then compares the greedy controller with
random actions on the same scenarios. The aim is to check that the controller learns a policy that
responds to the network state before any state-representation experiments.

**Status:** prepared, not run. `run_pilot.py` will not start until `approved_by_supervisor` is set to
`true` in `pilot_config.json`.

## Why the corrections are needed

In the original code, choosing "no action" (action 0) makes the controller decide again at the same
simulated time. A greedy controller that prefers action 0 therefore stops the clock. The stored
evaluations only finished because they ran at ε = 1.0, where every action is random. The saved
checkpoints also respond very little to their inputs, because training fitted one sample at a time and
the BatchNormalization statistics collapsed. Evidence is in `reproduction/reports/`.

## Corrections

All corrections live in `mtdnetwork/mtdai/mtd_ai.py` (`CORRECTIONS`) and are **off by default**, so the
original behaviour is unchanged unless a caller switches them on. `experiments/run.py` passes them
through to training (`execute_ai_training`) and evaluation (`execute_ai_model`).

| Switch | Original behaviour | When switched on | Used in |
|---|---|---|---|
| `no_action_waits` | Action 0 decides again at the same time | Action 0 waits one decision interval without deploying an MTD; training stores the wait as a transition | evaluation, training |
| `register_once` | Each chosen MTD is queued twice | Queued once | evaluation, training |
| `bounded_override` | The forced deployment after 2,000 s draws from 1 to n + 1, and n + 1 has no MTD | Draws from 1 to n | evaluation, training |
| `single_policy_draw` | Training makes a first decision that is always overwritten | One decision per step | training |
| `terminal_transitions` | `done` is always false | `done` is true when a step ends the episode | training |
| `batched_replay` | Replay fits the 32 sampled transitions one at a time | Fits them in one call, so BatchNormalization sees real batches | training |
| `log_decisions` | No decision record | Records time, branch (random, greedy or override), action, Q-values and outcome of every decision | evaluation, training |

Not changed, pending decisions: reward weights, input scaling, the LSTM input design, the 25% stop
and attacker sensitivity.

## Running

From the repository root, with the environment in `reproduction/environment/SETUP.md`:

```bash
python -m pytest experiments/pilot/tests -q            # the corrections behave as intended
python -m pytest reproduction/tests -q                 # the original behaviour is unchanged
```

After the settings in `pilot_config.json` are approved, set `approved_by_supervisor` to `true`,
record the date in `approval_note`, then:

```bash
python experiments/pilot/run_pilot.py smoke            # 25 nodes, execution check only
python experiments/pilot/run_pilot.py train --seed 1   # repeat for seeds 2 and 3
python experiments/pilot/run_pilot.py evaluate --seed 1
python experiments/pilot/run_pilot.py summarise
```

The random comparison uses the same code path at ε = 1.0, with the same corrections, interval and
scenario seeds; only the way actions are chosen differs.

Outputs go to `experiments/pilot/output/`, which is not tracked by git. The first thing to check is
`decisions_seed<N>.jsonl`: if the greedy controller chooses the same action in every state, it is
still not using its inputs.
