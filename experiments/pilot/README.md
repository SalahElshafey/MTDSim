# MTDShield pilot

Trains the MTDShield DDQN with the corrections switched on, then evaluates it greedily (ε = 0)
against fixed baselines on the same held-out scenarios. The aim is to establish that the controller
learns a policy that responds to the network state before any state-representation experiments.

**Status:** prepared, not run. `run_pilot.py` will not start until `approved_by_supervisor` is set to
`true` in `pilot_config.json`.

## Why the corrections are needed

In the original code, choosing "no action" (action 0) makes the controller decide again at the same
simulated time, so a greedy controller that prefers action 0 stops the clock. The stored evaluations
only finished because they ran at ε = 1.0, where every action is random and the model is never asked.
The saved checkpoints are also broken as trained models: their BatchNormalization `moving_variance`
is exactly 0 in 4 of 5 layers (read directly from the `.h5` file), the result of training on one
sample at a time. Evidence is in `reproduction/reports/`.

## Corrections

All corrections are in `mtdnetwork/mtdai/mtd_ai.py` (`CORRECTIONS`) and are **off by default**. With
all of them off, the code reproduces the original exactly: same attack records, MTD records and
trained weights for the same seeds (checked against commit `69c6625`), and `reproduction/tests`
checks the original defects are still there.

| Switch | Original behaviour | When switched on | Used in |
|---|---|---|---|
| `no_action_waits` | Action 0 decides again at the same time | Action 0 waits one decision interval without deploying | evaluation, training |
| `register_once` | Each chosen MTD is queued twice | Queued once | evaluation, training |
| `bounded_override` | The forced deployment after 2,000 time units draws from 1 to n + 1, and n + 1 has no MTD | Draws from 1 to n | evaluation, training |
| `single_policy_draw` | Training makes a first decision that is always overwritten | One decision per step | training |
| `terminal_transitions` | `done` is always false | `done` is true when the network is compromised | training |
| `batched_replay` | Replay fits 32 transitions one at a time, collapsing BatchNormalization | One fit on the whole minibatch | training |
| `log_decisions` | No decision record | Time, branch (random, greedy, override, baseline), action, Q-values and outcome of every decision | evaluation, training |
| `consistent_state` | Training divides the MTTC input by 10, evaluation does not | Both measure it the same way | training |
| `scale_inputs` | Raw inputs (time since last MTD reaches 2,000, MTD frequency is about 0.005) | Each input divided by a fixed reference scale and clipped to [0, 5] (`observation.FEATURE_SCALE`) | evaluation, training |
| `decision_transitions` | A transition only when an MTD finishes; suspended or dropped deployments, and waits, teach nothing | One transition per decision, from that decision to the next; needs `no_action_waits` | training |
| `fixed_reward` | Reward from the *observed* inputs, min-max scaled against replay memory, and read from the wrong positions for any feature subset | Reward from **all** inputs by name, on fixed scales, whatever the controller observes, minus `deploy_cost` for each deployment; needs `decision_transitions` | training |

`deploy_cost` (in `pilot_config.json`, or `--deploy-cost`) is the reward charged each time the
controller deploys an MTD. Without it, deploying is never worse than waiting, so "always deploy" is
optimal and reconfiguration behaviour cannot differ between state representations.

Not changed, pending decisions: the reward weights, the LSTM input design (six different inputs fed
as one sequence), the 25% stop, attack-triggered decisions, and the input definitions themselves
(the 60-unit window, and `ip_variability`, which records which kind of MTD last recorded addresses rather than whether they changed). Changing an input's
definition is part of the feature study, not a platform fix.

## Evaluation

Every policy runs on the same 30 held-out scenario seeds, so results are paired by scenario:

| Policy | What it is |
|---|---|
| `ddqn_greedy` | the trained controller at ε = 0 |
| `uniform_random` | uniform over the five actions: what the original evaluation measured |
| `always_deploy` | a random MTD at every decision: the periodic random schedule |
| `never_deploy` | waits every time; only the 2,000-unit forced deployment moves |

A training seed **passes** when all three hold:
1. fewer hosts compromised than `uniform_random` (95% interval of the paired difference below 0);
2. at most 25% more MTD time than `uniform_random`;
3. the greedy choices depend on the state: no single action takes more than 95% of them.

The pilot passes when at least 2 of the 3 training seeds pass.

## Running

The environment is in `reproduction/environment/SETUP.md`. Commands are for PowerShell from the
repository root; `$PY` is the environment's Python.

```powershell
$PY = "C:\Users\salah\.venvs\mtdshield-py311\Scripts\python.exe"

# 1. Check the code (about 40 s)
& $PY -m pytest experiments/pilot/tests -q -p no:cacheprovider -W ignore    # 19 passed: the corrections
cd reproduction
& $PY -m pytest tests -q -p no:cacheprovider -W ignore                     # 35 passed: original behaviour unchanged
cd ..
```

After the settings are approved, set `approved_by_supervisor` to `true` in `pilot_config.json` and
record the date in `approval_note`. Then:

```powershell
# 2. Execution check, 25 nodes (about 10 s; not a result)
& $PY experiments/pilot/run_pilot.py smoke

# 3. Choose the deployment cost on seed 1 (one model per cost)
foreach ($c in 0, 1, 3) {
    & $PY experiments/pilot/run_pilot.py train --seed 1 --deploy-cost $c
    & $PY experiments/pilot/run_pilot.py evaluate --seed 1 --deploy-cost $c
    & $PY experiments/pilot/run_pilot.py summarise --deploy-cost $c
}
```

Pick the smallest cost at which the controller both waits sometimes and keeps compromise low, write it
into `training.deploy_cost`, then train the other seeds with it:

```powershell
# 4. The pilot proper
foreach ($s in 1, 2, 3) {
    & $PY experiments/pilot/run_pilot.py train --seed $s
    & $PY experiments/pilot/run_pilot.py evaluate --seed $s
}
& $PY experiments/pilot/run_pilot.py summarise
```

## Outputs

Everything goes to `experiments/pilot/output/` (not tracked by git), named by cost and seed:

| File | Contents | Look at |
|---|---|---|
| `training_cost<c>_seed<N>.json` | one summary per episode: ε, actions, MTDs, compromised hosts, rewards | `reward_sum` should rise as ε falls |
| `evaluation_cost<c>_seed<N>.csv` | one row per scenario and policy | `hcr_total_at_horizon`, `mtd_total_duration` |
| `decisions_cost<c>_seed<N>.jsonl` | every decision with its Q-values | does the greedy action change with the state? |
| `summary_cost<c>.json` | each policy's means, paired differences, the three checks | `passes`, `proceed_to_feature_study` |
| `models/ddqn_cost<c>_seed<N>.h5` | trained controller | |
| `*.log` | the simulator's printed output | |
