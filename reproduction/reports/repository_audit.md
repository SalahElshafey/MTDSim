# Repository audit

Commit `5c0d8e580d224dc5738830b3aea670ffd6f0b65d`, branch `main`, working tree clean except for this
untracked `reproduction/` folder. All paths are relative to the repository root.

## Evaluation path

`experiments/run_trials/run_trials.py` or `run_experiment.ipynb` -> `Experiment.run_trials*`
(`experiments/run_trials/run_experiment.py`) -> `mtd_ai_simulation` -> `execute_ai_model`
(`experiments/run.py:192` and `:495`) -> `MTDAIOperation` -> metric rows from
`Evaluation.evaluation_result_by_compromise_checkpoint([0.05, 0.1, 0.15, 0.2, 0.25])`.

- **Model loading:** `legacy_h5_format.load_model_from_hdf5`, then `load_model` as a fallback.
- **Network:** `TimeNetwork(total_nodes=...)`, created fresh each trial when `new_network=True`.
- **Attacker:** `Adversary(network, attack_threshold=10)` with `AttackOperation` defaults.
- **Termination:** `env.run(until=finish_time)`. The MTD loop stops and `end_event` fires when
  `TimeNetwork.is_compromised` is true. Simulation time always runs to `finish_time`.
- **Snapshots:** `execute_ai_model` overwrites `snapshots/network_<n>n.pkl` in the working directory
  when `new_network=True`. The harness runs in a per-run scratch folder to avoid this.

## State, actions, reward, verified from source

| Tensor position | Input | Implementation |
|---|---|---|
| static 0 | HCR | unique hosts with a compromise record whose attack started in the last 60 time units, divided by total hosts |
| static 1 | APE | `Network.attack_path_exposure()`; see the target-node defect below |
| static 2 | ASR | compromised count from the same 60-unit window, divided by `SCAN_PORT` events among rows up to that count |
| static 3 | ROA | ROA of the most recently exploited vulnerability, else 0 |
| static 4 | risk | risk of the most recently exploited vulnerability, else 0 |
| series 0 | MTD frequency | completed MTDs / (last finish - first start) |
| series 1 | "MTTC" | mean duration of attack actions; not time to compromise |
| series 2 | time since last MTD | `env.now - last_mtd_triggered_time` |
| series 3 | SPV | difference between the two smallest recorded path lengths |
| series 4 | IP variability | position-wise comparison against `scorer.current_hosts_ip` |
| series 5 | attack type | integer code of the attacker's current process |

Inputs are raw and unscaled. The six series values are fed to the LSTM as if they were six time steps
of one variable. Their order is not a temporal history.

Actions, for the four-strategy list used by these models: 0 none, 1 CompleteTopologyShuffle,
2 IPShuffle, 3 OSDiversity, 4 ServiceDiversity (`MTDScheme._register_mtd_ai` uses index `action - 1`).

The reward (`calculate_reward`) is a weighted sum of normalised feature changes for the selected
feature list only, normalised against the current replay memory, so it depends on the feature set.

## Issue status

Evidence labelled **executed** was observed in a run or automated test.

### Confirmed defects

| Issue | Evidence | Location |
|---|---|---|
| Committed `mtd_ai_simulation` raises `TypeError`: the December merge dropped `custom_strategies` and `static_degrade_factor` | executed | `experiments/run.py:201` |
| Evaluation runs at epsilon 1.0: never passed, default 1.0. True in all 12 of the 14 origin branches that contain the evaluation code | source, and executed | `experiments/run.py:201,497` |
| Action 0 takes no simulated time | executed | `no_op_investigation.md` |
| Each MTD registered twice. The leftover entry stops the next decision being registered: decisions 1,2,3,4 register as 1,1,3,3 | executed | `mtd_ai_operation.py:106-110` |
| `target_node` is always `None` (`network_type = 1`), so `nx.shortest_path` returns paths to all nodes. APE averages over every reachable host, and the recorded "path length" is the reachable-host count | executed | `network.py:66,79,637,833` |
| `terminate_compromise_ratio` is ignored. Threshold is hardcoded to 0.25 | executed | `time_network.py` `is_compromised` |
| `network_size` is only a result label for AI runs. `total_nodes` alone sets the network | executed | `experiments/run.py:192-226` |
| Checkpoint HCR divides by the checkpoint count, not total hosts, so values sit near 1 | source, and stored data | `evaluation.py` |
| Output `time_to_compromise` is mean attack-action duration | source, and stored data | `evaluation.py` |
| SPV compares the two smallest recorded lengths, not the latest two | source | `mtd_ai_operation.py` |
| Reward depends on the selected feature list | source | `mtd_ai.py` `calculate_reward` |
| Results contain no seed; trials are unseeded | source | `experiments/run.py` |

### Observed, needs interpretation

- On 2,161 states observed in 55 historical-epsilon trials, the saved model's greedy action was 0 every
  time. See `epsilon_diagnostics.md`.
- The window-based HCR, ASR and MTTC inputs are zero at about 76% of decisions, and IP variability
  takes only the values 0 and 1 (from `manifests/observed_state_probe.json`).

- Saved model Q-values reach around one million in magnitude. See `epsilon_diagnostics.md`.
- Static-degrade forced action uses `randint(1, n + 1)`, which can produce an invalid action `n + 1`.
  It requires 2,000 time units without an MTD, and was not reached in the runs here.
- `run_trials.py` currently excludes the any-MTD `all_features` model (`# metric,` is commented out).

### Not verified

- The exact code, seeds and machine state of the historical runs. Stored CSVs contain none of them.
- The contribution of each individual defect to historical numbers.
