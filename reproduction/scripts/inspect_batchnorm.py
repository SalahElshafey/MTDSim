"""
Read the BatchNormalization statistics stored in a saved MTDShield checkpoint, without TensorFlow.

    python reproduction/scripts/inspect_batchnorm.py [checkpoint.h5 ...]

A layer trained only on batches of one sample sees a variance of 0 at every step, so its stored
moving_variance decays to exactly 0 and its gamma never receives a gradient (stays 1.0). Because these
numbers are stored in the file, no library version can produce or remove them.
"""
import sys
from pathlib import Path

import h5py
import numpy as np

DEFAULT = Path(__file__).resolve().parents[2] / "experiments/AI_model/models_will/new_models/all_features/main_network_all_features.h5"


def batchnorm_layers(path):
    """{layer: {weight name: array}} for every BatchNormalization layer in the checkpoint."""
    layers = {}
    with h5py.File(path, "r") as fh:
        def visit(name, obj):
            parts = name.split("/")
            if isinstance(obj, h5py.Dataset) and parts[0] == "model_weights" and parts[1].startswith("batch_normalization"):
                layers.setdefault(parts[1], {})[parts[-1].split(":")[0]] = obj[()]
        fh.visititems(visit)
    return dict(sorted(layers.items()))


def main(paths):
    for path in paths:
        print(path)
        layers = batchnorm_layers(path)
        collapsed = 0
        for layer, weights in layers.items():
            variance, gamma = weights["moving_variance"], weights["gamma"]
            collapsed += bool(np.all(variance == 0))
            print(f"  {layer:24s} moving_variance max {variance.max():.3e}  all zero: {bool(np.all(variance == 0))!s:5s}"
                  f"  gamma all 1.0: {bool(np.all(gamma == 1.0))}")
        print(f"  {collapsed} of {len(layers)} layers have moving_variance exactly 0")


if __name__ == "__main__":
    main(sys.argv[1:] or [DEFAULT])
