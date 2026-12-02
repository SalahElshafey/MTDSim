# Research positioning notes

For the dissertation. Based on the reports in `docs/thesis` and the code at the commits that produced
their results. The submitted literature review and proposal were not changed.

## What Ho (2024) did

Source: `docs/thesis/WIll_ho/GENG5512Report_Ho_22701889.pdf` and the code at `602b9ff`.

- **Metrics examined:** HCR, APE, ASR, ROA, risk, MTD frequency, MTTC, attack stage, time since last
  MTD, shortest-path variability and IP variability.
- **Conditions:** individual metrics, a "hybrid" set, and "all features", crossed with five MTD
  options (any MTD and each single technique), giving 50 models. Evaluated across MTD intervals and
  labelled network sizes.
- **Role of the metrics:** the report says each model optimises the specified metric(s) "in the
  reward". The code shows more: one feature list drives both the reward
  (`calculate_reward(..., self.features['static'], self.features['time'], ...)`) and the observation
  (`state_array = [value if key in self.features["static"] else 0 ...]`).
- **Architecture:** two-branch DDQN with fixed input width. Excluded inputs are zeroed.
- **Reward:** not held constant. It changes with the feature set.

So the earlier description of Ho as varying only the reward is incomplete. **Ho changed the objective
and the observation together.**

## What Tay (2024) did

Source: `docs/thesis/JooKai/GENG5512Report_Tay_22489437.pdf`, Sections 5.2-5.4 and 7.3.

- Hyperparameter studies, simulated attacker-detection sensitivity, and removal of whole modules.
- Module removal changes inputs and architecture at once.
- Section 7.3 names individual input metrics as future work.

## Overlap with this project

Both this project and Ho compare subsets of the same metrics in MTDShield, so feature-level analysis
in this system is not new. Do not claim it has not been done.

## Defensible contribution

This project holds the reward fixed across representations and changes only what the controller
observes. That separates two things Ho's design confounds: what the controller is asked to optimise,
and what information it has. Added contributions are leave-one-out and grouped removals under a fixed
objective, and an observability classification tied to how each input would be acquired.

Suggested wording: "Ho evaluated metric subsets by changing the reward and the observation together.
This study fixes the reward and varies only the observation, isolating the information value of each
input from its role in the objective."

## Caution for the comparison with earlier results

Earlier results should be cited with care. The committed evaluation path selects actions at epsilon
1.0, and this reproduction found the stored `all_features` results closely matched by random action
selection (see `baseline_reproduction.md`). Only the `all_features` any-MTD checkpoint was tested. Discuss
this with Dr Hong before relying on findings from other experiments, where differences between models
may reflect other factors. That has not been established for each experiment.

## Literature review note

Ho (2024) is not cited in the submitted literature review. Add it in the dissertation.
