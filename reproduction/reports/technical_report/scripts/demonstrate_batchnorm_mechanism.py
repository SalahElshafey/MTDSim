"""
Mechanism check for finding F-02 (BatchNormalization moving variance of zero).

Builds the MTDShield network with the repository's own create_network and fits it on synthetic
random inputs (not simulator data; this is not controller training), once one sample per call, as
the original replay does, and once 32 samples per call, as the batched_replay correction does. It
records the stored moving variance of each BatchNormalization layer afterwards.

Prediction from the Keras update rule moving_var <- m * moving_var + (1 - m) * batch_var with
m = 0.99: a batch of one has batch_var = 0 in every layer that normalises over the batch axis only,
so moving_var = 0.99**k after k calls. The layer after the sequence-returning LSTM normalises over
batch and time steps together, so its batch variance is not zero even for one sample.

Usage (repository root):  python reproduction/reports/technical_report/scripts/demonstrate_batchnorm_mechanism.py
"""
import json
import os
import random
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4))
sys.path.insert(0, ROOT)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import tensorflow as tf  # noqa: E402
from mtdnetwork.mtdai.mtd_ai import create_network  # noqa: E402

CALLS = 300
OUT = os.path.join(os.path.dirname(__file__), "..", "evidence", "batchnorm_mechanism.json")


def bn_variances(model):
    # Sort by creation order (the h5 names batch_normalization, _1, ... follow it), so index i here
    # is BN i of the report: 0, 1 static branch; 2 after LSTM(64, sequences); 3 after LSTM(32); 4 fusion.
    layers = [l for l in model.layers if isinstance(l, tf.keras.layers.BatchNormalization)]
    order = sorted(layers, key=lambda l: int(l.name.rsplit("_", 1)[1]) if l.name[-1].isdigit() else 0)
    return [{"layer_index": i, "input_rank": len(l.input.shape),
             "min_moving_variance": float(np.min(l.moving_variance.numpy())),
             "max_moving_variance": float(np.max(l.moving_variance.numpy())),
             "mean_moving_variance": float(np.mean(l.moving_variance.numpy()))} for i, l in enumerate(order)]


def run(batch):
    random.seed(0); np.random.seed(0); tf.random.set_seed(0)
    tf.keras.backend.clear_session()
    model = create_network(5, 5, 6)
    rng = np.random.default_rng(0)
    for _ in range(CALLS):
        s = rng.normal(size=(batch, 5)); t = rng.normal(size=(batch, 6, 1)); y = rng.normal(size=(batch, 5))
        model.fit([s, t], y, batch_size=batch, epochs=1, verbose=0)
    return bn_variances(model)


if __name__ == "__main__":
    result = {"calls": CALLS, "momentum": 0.99, "predicted_single_sample_variance": 0.99 ** CALLS,
              "inputs": "synthetic standard normal; not simulator data",
              "tensorflow": tf.__version__, "single_sample": run(1), "batch_32": run(32)}
    with open(OUT, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
