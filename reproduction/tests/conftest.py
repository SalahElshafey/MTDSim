"""Tests of the original implementation. Tests of the corrections are in experiments/pilot/tests."""
import os
import random
import sys
from pathlib import Path

import pytest

os.environ.update({"TF_CPP_MIN_LOG_LEVEL": "2", "TF_ENABLE_ONEDNN_OPTS": "0", "CUDA_VISIBLE_DEVICES": "-1", "MPLBACKEND": "Agg"})

TESTS_DIR = Path(__file__).resolve().parent
REPRO_ROOT = TESTS_DIR.parent
REPO_ROOT = REPRO_ROOT.parent
sys.path[:0] = [str(REPRO_ROOT / "scripts"), str(REPO_ROOT), str(REPO_ROOT / "experiments")]

MODEL = REPO_ROOT / "experiments/AI_model/models_will/new_models/all_features/main_network_all_features.h5"


@pytest.fixture(scope="session", autouse=True)
def isolated_cwd(tmp_path_factory):
    """Snapshot and Evaluation capture os.getcwd() at import; keep all simulator writes out of the repo."""
    scratch = tmp_path_factory.mktemp("cwd")
    (scratch / "experimental_data" / "results").mkdir(parents=True)
    (scratch / "snapshots").mkdir()
    previous = os.getcwd()
    os.chdir(scratch)
    yield scratch
    os.chdir(previous)


@pytest.fixture(scope="session")
def saved_model(isolated_cwd):
    from keras.src.legacy.saving import legacy_h5_format
    from tensorflow.keras.losses import MeanSquaredError

    return legacy_h5_format.load_model_from_hdf5(str(MODEL), custom_objects={"mse": MeanSquaredError()})


@pytest.fixture()
def seeded():
    import numpy as np

    random.seed(7)
    np.random.seed(7)
