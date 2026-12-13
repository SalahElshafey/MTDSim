# Controller fixes, December 2026

Follows Dr Hong's request (9 December 2026) to find why the AI model appeared to work and now does
not. Evidence labelled **executed** was observed in a run or automated test in this repository;
**source** means read from the code only.

## Was it broken dependencies? No

| Evidence | Level |
|---|---|
| `scripts/inspect_batchnorm.py` reads `main_network_all_features.h5` with h5py only: `moving_variance` is exactly 0 in 4 of 5 BatchNormalization layers and every `gamma` is exactly 1.0. These values are stored in the file; no library version produces or removes them. | executed |
| The one layer that is not zero follows an LSTM that returns a sequence, so it saw six values per update. This matches training on one sample at a time. | executed + source |
| Marc Labouchardiere's forensic record (`docs/implementation/pipeline/ogasp/mtd_ai_forensics.md` on `main`, August 2026) found the same under TensorFlow 2.21 / Keras 3.14 for every one of Tay's checkpoints. | his record |
| The environment here uses the Keras version recorded inside the checkpoint (3.5.0). | executed |
| The results that showed the model "working" ran at ε = 1.0, which never calls the model, and random actions reproduce them (`baseline_reproduction.md`). | executed |

## Further defects found

| Defect | Level | Fixed by |
|---|---|---|
| With a feature subset, `calculate_reward` reads the wrong positions: ROA-only, risk-only and ROA+risk rewards are always 0 (test `test_reward_reads_the_wrong_positions_for_a_feature_subset`) | executed | `fixed_reward` |
| The reward is computed from the *observed* inputs, so removing an input also changes the reward | source | `fixed_reward` |
| The reward has no cost for deploying, so "always deploy" is optimal (Marc's MTDAI-05) | source | `deploy_cost` |
| The reward's min-max scale is taken from replay memory, which drifts; and it reads `item[5]` (next series) where `item[1]` is meant (MTDAI-12) | source | `fixed_reward` |
| Training divides the MTTC input by 10, evaluation does not (MTDAI-13) | source | `consistent_state` |
| A deployment that is suspended or dropped stores no transition, and waits and deployments cover different time spans (MTDAI-14) | source | `decision_transitions` |
| `attack_type` raised an error whenever it was withheld (`attacker_sensitivity` < 1); it now reports 7 (unknown) | source | always |
| `ip_variability` does not measure address change (see the erratum below) | executed | not changed: an input definition, for the feature study |

With all corrections off, the cleaned code gives the same attack records (apart from random host
UUIDs), MTD records and trained weights as commit `69c6625` for the same seeds (executed).

## Erratum (13 December 2026)

The first version of this report said `ip_variability` "is 0 whenever the host count is unchanged".
That was imprecise. `technical_report/scripts/diagnose_ip_variability.py` (5 seeds, 50 hosts) shows the
value depends only on which MTD last recorded addresses: after an IP shuffle it is 1, and stays 1 with
no further change and after OS diversity; after a complete topology shuffle it is 0. IPShuffle records
the addresses of non-exposed hosts only (45 of 50), so the comparison is position by position between
lists in different orders; CompleteTopologyShuffle records every host, the lengths match, and the
previous list is compared with itself. The technical report (finding F-11) gives the full account.

## Not yet established

Whether a controller retrained with all corrections learns a state-dependent policy that beats the
baselines. That is the pilot in `experiments/pilot/`, which waits for the settings to be approved.

## Credit

Several of these defects (ε = 1.0, the no-op, BatchNorm collapse, double registration, no terminal
transitions, no cost term, MTTC ÷ 10, missing transitions for suspended deployments) were first
recorded by Marc Labouchardiere (2026), as was the `attack_type` error (his `intent_conformance_audit.md`,
IS-AI-06). The subset misreading and the IP-variability comparison do not appear in his records and
were found here.
