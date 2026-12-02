# Baseline reproduction

**Result: the stored `final_trials` all-features distributions were reproduced statistically at the
historical epsilon of 1.0, with the external adapter described below. They were not reproduced
number for number, because the historical seeds are unknown.**

A trained policy was not reproduced, because at that epsilon the model selects no actions.

## Runs

Checkpoint `new_models/all_features/main_network_all_features.h5` (SHA-256 begins `9c4361fbb4db`), no
retraining. Category `compat_adapted_reproduction`, epsilon 1.0, 150 nodes, horizon 15,000.

| MTD interval | New trials | Historical trials | Consistent metric comparisons | Details |
|---:|---:|---:|---|---|
| 200 | 201 | 1,623 | 45 of 45 | `comparison/i200n150__compat_adapted_reproduction.md` |
| 100 | 60 | 1,923 | 44 of 45 | `comparison/i100n150__compat_adapted_reproduction.md` |
| 50 | 60 | 1,500 | 40 of 45 | `comparison/i50n150__compat_adapted_reproduction.md` |

A comparison counts as consistent when the 95% interval for the mean difference includes zero, or the
means are equal within floating-point tolerance. Nine metrics were compared at five compromise
checkpoints. All 321 trials exited normally.

Three limits apply to reading this table:

- Consistency means no difference was detected. It does not prove the distributions are equal.
- With 135 comparisons, a few differences are expected by chance, and rows within a trial are correlated.
- Metrics from the final network state repeat at every checkpoint, so one difference appears five times.

## Differences found

| Interval | Metric | Historical | Reproduced | Relative | Reading |
|---:|---|---:|---:|---:|---|
| 100 | ASR at 0.15 | 0.3107 | 0.3257 | +4.8% | One isolated comparison; other ASR checkpoints agree |
| 50 | MEF, all checkpoints | 0.0092 | 0.0093 | +1.2% | One small difference, repeated across five rows |

## Selected values at the 0.25 checkpoint, interval 200

| Metric | Historical | Reproduced | Relative difference | Note |
|---|---:|---:|---:|---|
| ASR | 0.4646 | 0.4658 | +0.3% | `SCAN_PORT` events as the attempt count |
| `time_to_compromise` | 9.2824 | 9.2842 | +0.0% | Mean attack-action duration, not time to compromise |
| `host_compromise_ratio` | 1.0133 | 1.0133 | 0.0% | Divides by checkpoint count, so close to 1 by construction |
| MEF | 0.0051 | 0.0051 | +0.0% | Uses simulated time, final state, not the checkpoint |
| Attack-path exposure | 0.1386 | 0.1447 | +4.4% | Averages over reachable hosts because `target_node` is `None` |
| ROA | 1.5287 | 1.6308 | +6.7% | Heavy-tailed, from the final state |
| Risk | 2.4074 | 2.5674 | +6.7% | From the final state |

The simulation characteristics also align: every checkpoint was reached in all reproduced trials,
and in at least 99.7% of historical trials at every interval.

## Metric definitions checked

| Metric | Finding |
|---|---|
| HCR | Denominator is the checkpoint host count. Corrected value (total hosts) is stored separately in `result.json` |
| ASR | Numerator is the checkpoint count, denominator counts `SCAN_PORT` events on attempted hosts |
| MTTC | Reported value is mean action duration. Simulated time to reach each checkpoint is stored separately as a corrected measure |
| MTD frequency | Simulated time, whole trial |
| Reconfiguration effort | No cost metric exists. Executed counts and durations are in `trial_metrics` |

At short intervals, chosen actions far exceed executed MTDs (interval 50: about 212 chosen, about 99
executed per trial), because of resource contention and the duplicate-registration defect.

## Not done

- Other checkpoints and metric subsets were not evaluated.
- A valid greedy-policy baseline was not possible without changing simulator behaviour.
- Number-for-number reproduction: historical seeds were not recorded.

## Adaptation and environment

The adapter forwards two arguments that the committed function lost. See `README.md`. The software
environment is compatible with, but not known to be identical to, the original.
