"""
Offline probes that need no simulator changes:
  1. Which action would the saved all_features checkpoint choose greedily on the states actually
     observed during historical-epsilon trials?
  2. Are any of the controller's input features constant or missing in those trials?
Writes manifests/observed_state_probe.json.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

os.environ.update({"TF_CPP_MIN_LOG_LEVEL": "2", "TF_ENABLE_ONEDNN_OPTS": "0", "CUDA_VISIBLE_DEVICES": "-1"})

STATIC = ["host_compromise_ratio", "attack_path_exposure", "overall_asr_avg", "roa", "risk"]
SERIES = ["mtd_freq", "overall_mttc_avg", "time_since_last_mtd", "shortest_path_variability", "ip_variability", "attack_type"]
MODEL = common.REPO_ROOT / "experiments/AI_model/models_will/new_models/all_features/main_network_all_features.h5"


def main():
    import numpy as np
    from keras.src.legacy.saving import legacy_h5_format
    from tensorflow.keras.losses import MeanSquaredError

    static, series, trials = [], [], 0
    for path in sorted((common.RESULTS_ROOT / "compat_adapted_reproduction").glob("i200n150_*/result.json")):
        result = common.read_json(path)
        if result.get("termination_reason") != "simulation_returned":
            continue
        trials += 1
        for sample in result["feature_samples"]:
            static.append(sample["static"])
            series.append(sample["time_series"])
    static, series = np.array(static, dtype=float), np.array(series, dtype=float)

    model = legacy_h5_format.load_model_from_hdf5(str(MODEL), custom_objects={"mse": MeanSquaredError()})
    q = np.vstack([model.predict([static[i:i + 512], series[i:i + 512]], verbose=0) for i in range(0, len(static), 512)])
    greedy = q.argmax(axis=1)
    counts = {str(a): int((greedy == a).sum()) for a in range(q.shape[1])}

    def describe(names, values):
        return {
            name: {"min": float(values[:, i].min()), "max": float(values[:, i].max()), "mean": float(values[:, i].mean()),
                   "fraction_zero": float((values[:, i] == 0).mean()), "distinct_values": int(np.unique(values[:, i]).size)}
            for i, name in enumerate(names)
        }

    report = {
        "generated_at": common.utc_iso(), "trials": trials, "states": int(len(static)), "greedy_action_counts": counts,
        "fraction_greedy_no_operation": counts["0"] / len(static),
        "q_value_mean_by_action": [float(v) for v in q.mean(axis=0)],
        "q_value_abs_max": float(np.abs(q).max()),
        "input_features": {"static": describe(STATIC, static), "time_series": describe(SERIES, series)},
    }
    common.write_json(common.REPRO_ROOT / "manifests" / "observed_state_probe.json", report)
    print({k: report[k] for k in ("trials", "states", "greedy_action_counts", "fraction_greedy_no_operation", "q_value_abs_max")})
    for group in report["input_features"].values():
        for name, stats in group.items():
            print(f"{name:28s} min={stats['min']:.4g} max={stats['max']:.4g} mean={stats['mean']:.4g} zero={stats['fraction_zero']:.2f} distinct={stats['distinct_values']}")


if __name__ == "__main__":
    main()
