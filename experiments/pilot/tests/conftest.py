"""Tests of the corrections in mtd_ai.CORRECTIONS. The original behaviour is covered by reproduction/tests."""
import os
import random
import sys
from pathlib import Path

import pytest

os.environ.update({"TF_CPP_MIN_LOG_LEVEL": "2", "TF_ENABLE_ONEDNN_OPTS": "0", "CUDA_VISIBLE_DEVICES": "-1", "MPLBACKEND": "Agg"})

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parents[2]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "experiments")]


@pytest.fixture(scope="session", autouse=True)
def isolated_cwd(tmp_path_factory):
    """Keep all simulator writes (snapshots, results) out of the repository."""
    scratch = tmp_path_factory.mktemp("cwd")
    (scratch / "experimental_data" / "results").mkdir(parents=True)
    (scratch / "snapshots").mkdir()
    previous = os.getcwd()
    os.chdir(scratch)
    yield scratch
    os.chdir(previous)


@pytest.fixture()
def seeded():
    import numpy as np

    random.seed(7)
    np.random.seed(7)
