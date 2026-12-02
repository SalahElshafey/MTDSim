import hashlib
import json

import numpy as np

from conftest import MODEL, REPRO_ROOT

EXPECTED_SHA_PREFIX = "9c4361fbb4db"


def test_original_modules_import(isolated_cwd):
    import run  # noqa: F401
    from mtdnetwork.mtdai import mtd_ai  # noqa: F401
    from mtdnetwork.operation import mtd_ai_operation  # noqa: F401


def test_pinned_versions_match_checkpoint_metadata():
    import h5py
    import keras

    with h5py.File(MODEL, "r") as handle:
        assert handle.attrs["keras_version"] == keras.__version__


def test_checkpoint_identity():
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest().startswith(EXPECTED_SHA_PREFIX)


def test_inventory_lists_all_any_mtd_and_strategy_models():
    inventory = json.loads((REPRO_ROOT / "manifests" / "checkpoint_inventory.json").read_text())
    assert len(inventory["checkpoints"]) == 6
    assert all(item["loads"] and item["q_values_finite"] for item in inventory["checkpoints"])


def test_model_shapes_and_action_dimension(saved_model):
    assert saved_model.input_shape == [(None, 5), (None, 6, 1)]
    assert saved_model.output_shape == (None, 5)


def test_finite_q_values_using_the_rank_choose_action_supplies(saved_model):
    q = saved_model.predict([np.zeros((1, 5)), np.zeros((1, 6))], verbose=0)
    assert q.shape == (1, 5) and np.isfinite(q).all()


def test_both_input_branches_influence_output(saved_model):
    rng = np.random.default_rng(1)
    static, series = rng.random((1, 5)), rng.random((1, 6))
    base = saved_model.predict([static, series], verbose=0)
    assert not np.allclose(base, saved_model.predict([static * 3, series], verbose=0))
    assert not np.allclose(base, saved_model.predict([static, series * 3], verbose=0))
