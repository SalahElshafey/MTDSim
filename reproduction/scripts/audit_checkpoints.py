"""Inventory the saved all_features checkpoints: identity, structure, loadability, inference."""
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

os.environ.update({"TF_CPP_MIN_LOG_LEVEL": "2", "TF_ENABLE_ONEDNN_OPTS": "0", "CUDA_VISIBLE_DEVICES": "-1"})

MODEL_DIR = common.REPO_ROOT / "experiments" / "AI_model" / "models_will"
CANDIDATES = sorted((MODEL_DIR / "new_models" / "all_features").glob("*.h5")) + sorted(MODEL_DIR.glob("main_network_all_features*.h5"))


def git_history(path):
    relative = path.relative_to(common.REPO_ROOT).as_posix()
    output = subprocess.check_output(
        ["git", "-c", "core.longpaths=true", "log", "--all", "--format=%h %ad %s", "--date=short", "--", relative],
        cwd=str(common.REPO_ROOT),
    ).decode(errors="replace")
    return output.strip().splitlines()


def inspect(path, load_model, np):
    import h5py

    with h5py.File(path, "r") as handle:
        attrs = dict(handle.attrs)
        model_config = json.loads(attrs["model_config"])
        groups = list(handle.keys())
    layers = model_config["config"]["layers"]
    inputs = [(l["config"].get("batch_shape") or l["config"].get("batch_input_shape")) for l in layers if l["class_name"] == "InputLayer"]
    entry = {
        "file": path.relative_to(common.REPO_ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": common.sha256_file(path),
        "keras_version_in_file": attrs.get("keras_version"), "backend_in_file": attrs.get("backend"),
        "full_model_with_architecture": "model_config" in attrs, "hdf5_groups": groups, "declared_inputs": inputs,
        "layer_classes": [l["class_name"] for l in layers], "git_history": git_history(path),
        "training_seed": "unknown: not stored in file or repository", "training_settings": "not stored in file; see baseline_configuration_audit.md",
    }
    try:
        model = load_model(path)
        entry["loads"] = True
        entry["output_shape"] = str(model.output_shape)
        entry["trainable_parameters"] = int(sum(np.prod(w.shape) for w in model.trainable_weights))
        static_width = inputs[0][1]
        series_width = inputs[1][1]
        rng = np.random.default_rng(0)
        static = rng.random((1, static_width))
        series_flat = rng.random((1, series_width))  # the rank choose_action actually supplies
        q_flat = model.predict([static, series_flat], verbose=0)
        try:
            q_explicit = model.predict([static, series_flat.reshape((1, series_width, 1))], verbose=0)
            entry["explicit_series_rank_predict"] = "ok"
            entry["flat_and_explicit_series_rank_match"] = bool(np.allclose(q_flat, q_explicit))
        except Exception as exc:
            entry["explicit_series_rank_predict"] = f"fails in this environment: {exc!r}"
        entry["q_values_on_random_input"] = [float(v) for v in q_flat[0]]
        entry["q_values_finite"] = bool(np.isfinite(q_flat).all())
        changed = model.predict([static, series_flat * 2.0], verbose=0)
        entry["series_branch_affects_output"] = not bool(np.allclose(q_flat, changed))
        changed = model.predict([static * 2.0, series_flat], verbose=0)
        entry["static_branch_affects_output"] = not bool(np.allclose(q_flat, changed))
    except Exception as exc:
        entry["loads"] = False
        entry["load_error"] = repr(exc)
    return entry


def main():
    import numpy as np
    from keras.src.legacy.saving import legacy_h5_format
    from tensorflow.keras.losses import MeanSquaredError

    def load_model(path):
        # Same first loader as experiments/run.py::execute_ai_model.
        return legacy_h5_format.load_model_from_hdf5(str(path), custom_objects={"mse": MeanSquaredError()})

    inventory = [inspect(path, load_model, np) for path in CANDIDATES]
    common.write_json(common.REPRO_ROOT / "manifests" / "checkpoint_inventory.json", {"generated_at": common.utc_iso(), "checkpoints": inventory})
    for item in inventory:
        print(item["file"].split("/")[-1], item.get("loads"), item["declared_inputs"], item.get("output_shape"),
              item.get("q_values_finite"), item.get("static_branch_affects_output"), item.get("series_branch_affects_output"), item["sha256"][:12], item.get("load_error", ""))


if __name__ == "__main__":
    main()
