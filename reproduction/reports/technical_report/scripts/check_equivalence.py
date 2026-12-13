"""
Historical-equivalence check (finding V-EQ): with every correction off, does a code version behave
exactly like another for the same seeds?

    python reproduction/reports/technical_report/scripts/check_equivalence.py ROOT_A ROOT_B [ROOT_C ...]

Each ROOT is a checkout of the repository (for example git worktrees at 5c0d8e5, 69c6625 and the
current commit). Each is run in its own Python process, so their modules never mix. Conditions:

  eval_eps1_seed3, eval_eps1_seed4   evaluation of the saved any-MTD checkpoint at epsilon 1.0
                                     (the historical setting; the model is never called)
  eval_eps0.5_seed5                  evaluation at epsilon 0.5, so the model's predict path runs
  train_eps1_seed9                   two training episodes with replay from the start (batch 8)
  train_eps0.5_seed10                the same at epsilon 0.5, so training also calls the model

40 hosts, MTD interval 200, horizon 3,000 (evaluation) or 2,000 (training). For each condition it
fingerprints the attack record (without host UUID columns, which come from uuid4 and are not seeded),
the MTD record, and the trained weights (SHA-256, first 16 hex digits).
Corrections are never passed, so every version runs its default (original) behaviour.
"""
import hashlib
import inspect
import json
import os
import subprocess
import sys
import tempfile

CONDITIONS = [("eval", 1.0, 3), ("eval", 1.0, 4), ("eval", 0.5, 5), ("train", 1.0, 9), ("train", 0.5, 10)]
FEATURES = {"static": ["host_compromise_ratio", "attack_path_exposure", "overall_asr_avg", "roa", "risk"],
            "time": ["mtd_freq", "overall_mttc_avg", "time_since_last_mtd", "shortest_path_variability",
                     "ip_variability", "attack_type"]}


def fingerprint(frame):
    frame = frame.drop(columns=[c for c in frame.columns if "uuid" in c], errors="ignore")
    return hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()[:16]


def worker(root):
    sys.path[:0] = [root, os.path.join(root, "experiments")]
    os.environ.update({"TF_CPP_MIN_LOG_LEVEL": "2", "MPLBACKEND": "Agg"})
    os.chdir(tempfile.mkdtemp())
    for d in ("snapshots", "experimental_data/results", "experimental_data/plots", "AI_model"):
        os.makedirs(d, exist_ok=True)
    import contextlib
    import io
    import random

    import numpy as np
    import tensorflow as tf

    import run
    from mtdnetwork.mtd.completetopologyshuffle import CompleteTopologyShuffle
    from mtdnetwork.mtd.ipshuffle import IPShuffle
    from mtdnetwork.mtd.osdiversity import OSDiversity
    from mtdnetwork.mtd.servicediversity import ServiceDiversity

    strategies = [CompleteTopologyShuffle, IPShuffle, OSDiversity, ServiceDiversity]
    model = os.path.join(root, "experiments/AI_model/models_will/new_models/all_features/main_network_all_features.h5")
    results = {}
    for kind, epsilon, seed in CONDITIONS:
        random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)
        name = f"{kind}_eps{epsilon:g}_seed{seed}"
        with contextlib.redirect_stdout(io.StringIO()):
            if kind == "eval":
                ev = run.execute_ai_model(features=FEATURES, finish_time=3000, mtd_interval=200, scheme="mtd_ai",
                                          custom_strategies=strategies, total_nodes=40, new_network=True,
                                          epsilon=epsilon, attacker_sensitivity=1, model_path=model)
                results[name] = {"attack_record": fingerprint(ev._attack_record), "attack_rows": len(ev._attack_record),
                                 "mtd_record": fingerprint(ev._mtd_record), "mtd_rows": len(ev._mtd_record)}
            else:
                kwargs = dict(features=FEATURES, finish_time=2000, mtd_interval=200, custom_strategies=strategies,
                              scheme="mtd_ai", total_nodes=40, new_network=True, state_size=5, time_series_size=6,
                              action_size=5, epsilon=epsilon, epsilon_decay=1.0, batch_size=8, train_start=8,
                              episodes=2, file_name=name)
                if "model_save_path" in inspect.signature(run.execute_ai_training).parameters:
                    kwargs["model_save_path"] = f"AI_model/main_network_{name}.h5"
                run.execute_ai_training(**kwargs)
                saved = tf.keras.models.load_model(f"AI_model/main_network_{name}.h5", compile=False)
                weights = np.concatenate([w.ravel() for w in saved.get_weights()])
                results[name] = {"weights": hashlib.sha256(weights.tobytes()).hexdigest()[:16]}
    print("RESULT " + json.dumps(results))


def main(roots):
    outcomes = {}
    for root in roots:
        proc = subprocess.run([sys.executable, __file__, "--worker", root], capture_output=True, text=True)
        line = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
        if proc.returncode or not line:
            sys.exit(f"{root} failed:\n{proc.stderr[-3000:]}")
        outcomes[root] = json.loads(line[-1][7:])
    reference = roots[0]
    identical = all(outcomes[r] == outcomes[reference] for r in roots)
    print(json.dumps({"roots": roots, "conditions": [f"{k}_eps{e:g}_seed{s}" for k, e, s in CONDITIONS],
                      "fingerprints": outcomes, "all_identical": identical}, indent=2))
    return 0 if identical else 1


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
    else:
        sys.exit(main(sys.argv[1:]))
