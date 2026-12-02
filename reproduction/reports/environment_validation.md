# Environment validation

Status: the environment imports the original modules, loads all six `all_features` checkpoints,
produces finite Q-values and runs the simulator. These were executed, not inferred. Evidence is in
`tests/test_environment_and_checkpoints.py` and `manifests/checkpoint_inventory.json`.

## Why `environment.yml` is not usable as written

- It lists no TensorFlow or Keras, although `experiments/run.py` imports both.
- `experiments/run.py:32` imports `keras.src.legacy.saving`, which exists only in Keras 3.
- It pins `numpy==1.20.2`, which is older than Keras 3 and TensorFlow 2.17 need.

`environment.yml` was not installed. These points come from reading its contents and package
requirements.

## How versions were chosen

The checkpoints record their own Keras version and backend in HDF5 attributes: Keras 3.5.0 with the
TensorFlow backend. Keras was pinned to exactly that version, and TensorFlow 2.17.1 was chosen as a
compatible runtime.

## Differences from the original machine

The original evaluation environment is not recorded. A hard-coded `/Users/williamho/...` path and
a "For Mac" comment suggest macOS, and the TensorFlow and Python versions used then are unknown.
This environment is therefore compatible, not identical. Numerical differences from platform or
library versions cannot be excluded.

## Observed quirk

`model.predict` accepts the time-series input at rank 2, `(1, 6)`, which is what `choose_action`
supplies. Passing the declared rank 3, `(1, 6, 1)`, raises `ValueError: as_list() is not defined on
an unknown TensorShape` in this environment. Results use the rank-2 route, as the original code does.
