"""
MTDShield pilot: train the DDQN with the corrections on, then compare it with random actions.

The script only runs once pilot_config.json has "approved_by_supervisor": true.
Run from the repository root, in this order:

    python experiments/pilot/run_pilot.py smoke                # execution check, 25 nodes
    python experiments/pilot/run_pilot.py train --seed 1       # repeat for each training seed
    python experiments/pilot/run_pilot.py evaluate --seed 1    # greedy DDQN vs random on the same scenarios
    python experiments/pilot/run_pilot.py summarise            # paired differences and the decision rule

Outputs (experiments/pilot/output/, not tracked by git):
    models/ddqn_seed<N>.h5             trained controller
    training_seed<N>.json              one summary per training episode
    evaluation_seed<N>.csv             one row per scenario and policy
    decisions_seed<N>.jsonl            every decision: Q-values, branch, action, outcome
    summary.json                       results per training seed and the decision rule
"""
import argparse
import contextlib
import csv
import importlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

PILOT_DIR = Path(__file__).resolve().parent
REPO_ROOT = PILOT_DIR.parent.parent
OUTPUT = PILOT_DIR / "output"
STRATEGY_MODULES = {
    "CompleteTopologyShuffle": "mtdnetwork.mtd.completetopologyshuffle",
    "IPShuffle": "mtdnetwork.mtd.ipshuffle",
    "OSDiversity": "mtdnetwork.mtd.osdiversity",
    "ServiceDiversity": "mtdnetwork.mtd.servicediversity",
}
CHECKPOINTS = (0.05, 0.1, 0.25)


def load_config():
    with open(PILOT_DIR / "pilot_config.json", encoding="utf-8") as fh:
        return json.load(fh)


def require_approval(config):
    if not config.get("approved_by_supervisor"):
        sys.exit("pilot_config.json is not approved yet. Agree the settings with the supervisor, "
                 "then set approved_by_supervisor to true and record the date in approval_note.")


def git_commit():
    try:
        return subprocess.check_output(["git", "-c", "core.longpaths=true", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception as exc:
        return f"unavailable: {exc}"


def seed_everything(seed):
    import numpy as np
    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


@contextlib.contextmanager
def simulator_workspace(log_name):
    """Run the simulator in output/cwd, since it writes relative to the working directory, and send its prints to a log."""
    work = OUTPUT / "cwd"
    for sub in ("snapshots", "experimental_data/results", "experimental_data/plots", "AI_model"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    previous = os.getcwd()
    os.chdir(work)
    sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "experiments")]
    with open(OUTPUT / log_name, "a", encoding="utf-8") as log, contextlib.redirect_stdout(log):
        try:
            yield
        finally:
            os.chdir(previous)


def strategies(config):
    return [getattr(importlib.import_module(STRATEGY_MODULES[n]), n) for n in config["mtd_strategies"]]


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)


# ---------------------------------------------------------------- training
def train(config, seed, env_settings, episodes, tag):
    import run

    summaries = []
    model_path = OUTPUT / "models" / f"ddqn_{tag}seed{seed}.h5"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    t = config["training"]
    seed_everything(seed)
    started = time.time()
    run.execute_ai_training(
        features=config["features"], start_time=0, finish_time=env_settings["finish_time"],
        mtd_interval=env_settings["mtd_interval"], custom_strategies=strategies(config), scheme="mtd_ai",
        total_nodes=env_settings["total_nodes"], new_network=True,
        state_size=t["state_size"], time_series_size=t["time_series_size"], action_size=len(config["mtd_strategies"]) + 1,
        gamma=t["gamma"], epsilon=t["epsilon_start"], epsilon_min=t["epsilon_min"], epsilon_decay=t["epsilon_decay"],
        batch_size=t["batch_size"], train_start=t["train_start"], episodes=episodes,
        static_degrade_factor=env_settings["static_degrade_factor"], corrections=config["corrections"],
        model_save_path=str(model_path), episode_summaries=summaries,
    )
    write_json(OUTPUT / f"training_{tag}seed{seed}.json", {
        "training_seed": seed, "git_commit": git_commit(), "wall_seconds": time.time() - started,
        "environment": env_settings, "training": t, "episodes": episodes, "corrections": config["corrections"],
        "model_path": str(model_path), "episode_summaries": summaries,
    })
    return model_path


# ---------------------------------------------------------------- evaluation
def trial_metrics(evaluation, total_nodes):
    attack, mtd = evaluation._attack_record, evaluation._mtd_record
    compromised = evaluation.compromised_num()
    row = {"compromised_hosts": compromised, "hcr_total_at_horizon": compromised / total_nodes}
    for ratio in CHECKPOINTS:
        value = None
        if "cumulative_compromised_hosts" in attack.columns and len(attack):
            reached = attack[attack["cumulative_compromised_hosts"] >= ratio * total_nodes]
            value = None if reached.empty else float(reached["finish_time"].min())
        row[f"sim_time_to_{ratio}"] = value
    row["mtds_executed"] = int(len(mtd))
    row["mtd_total_duration"] = float(mtd["duration"].sum()) if len(mtd) else 0.0
    for name in STRATEGY_MODULES:
        row[f"executed_{name}"] = int((mtd["name"] == name).sum()) if len(mtd) else 0
    log = getattr(evaluation, "decision_log", [])
    row["decisions"] = len(log)
    for action in range(len(STRATEGY_MODULES) + 1):
        row[f"chose_{action}"] = sum(1 for d in log if d["action"] == action)
    for outcome in ("wait", "executed", "suspended", "dropped", "abandoned_network_compromised", "executing", "redecide_same_time"):
        row[f"outcome_{outcome}"] = sum(1 for d in log if d["outcome"] == outcome)
    row["overrides"] = sum(1 for d in log if d["branch"] == "override")
    row["ran_suspended_instead"] = sum(1 for d in log if d["from_suspended"])
    return row


def evaluate(config, seed, model_path, env_settings, scenario_seeds, tag):
    import run

    rows_path = OUTPUT / f"evaluation_{tag}seed{seed}.csv"
    decisions_path = OUTPUT / f"decisions_{tag}seed{seed}.jsonl"
    rows = []
    with open(decisions_path, "w", encoding="utf-8") as decisions:
        for scenario in scenario_seeds:
            for policy, spec in config["evaluation"]["policies"].items():
                seed_everything(scenario)  # both policies start from the same network
                started = time.time()
                evaluation = run.execute_ai_model(
                    features=config["features"], start_time=0, finish_time=env_settings["finish_time"],
                    mtd_interval=env_settings["mtd_interval"], scheme="mtd_ai", custom_strategies=strategies(config),
                    total_nodes=env_settings["total_nodes"], new_network=True, epsilon=spec["epsilon"],
                    attacker_sensitivity=env_settings["attacker_sensitivity"], model_path=str(model_path),
                    static_degrade_factor=env_settings["static_degrade_factor"], corrections=config["corrections"],
                )
                row = {"training_seed": seed, "scenario_seed": scenario, "policy": policy, "epsilon": spec["epsilon"],
                       "wall_seconds": round(time.time() - started, 2), **trial_metrics(evaluation, env_settings["total_nodes"])}
                rows.append(row)
                for entry in evaluation.decision_log:
                    decisions.write(json.dumps({"training_seed": seed, "scenario_seed": scenario, "policy": policy, **entry}) + "\n")
    with open(rows_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows_path


# ---------------------------------------------------------------- summary
def summarise(config, tag=""):
    import numpy as np
    from scipy import stats

    rule = config["decision_rule"]
    per_seed, better = {}, 0
    for path in sorted(OUTPUT.glob(f"evaluation_{tag}seed*.csv")):
        with open(path, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        seed = rows[0]["training_seed"]
        by = {(r["scenario_seed"], r["policy"]): r for r in rows}
        scenarios = sorted({r["scenario_seed"] for r in rows})
        pairs = [(by[(s, "ddqn_greedy")], by[(s, "matched_random")]) for s in scenarios
                 if (s, "ddqn_greedy") in by and (s, "matched_random") in by]
        diff = np.array([float(d["hcr_total_at_horizon"]) - float(r["hcr_total_at_horizon"]) for d, r in pairs])
        ddqn_time = np.mean([float(d["mtd_total_duration"]) for d, _ in pairs])
        rand_time = np.mean([float(r["mtd_total_duration"]) for _, r in pairs])
        n = len(diff)
        half = stats.t.ppf(0.5 + rule["confidence"] / 2, n - 1) * diff.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
        extra_time = (ddqn_time - rand_time) / rand_time if rand_time else float("nan")
        passes = bool(n > 1 and diff.mean() + half < 0 and extra_time <= rule["max_extra_mtd_time_fraction"])
        better += passes
        per_seed[seed] = {
            "paired_scenarios": n, "mean_difference_ddqn_minus_random": float(diff.mean()) if n else None,
            "ci_low": float(diff.mean() - half) if n > 1 else None, "ci_high": float(diff.mean() + half) if n > 1 else None,
            "mean_mtd_time_ddqn": float(ddqn_time), "mean_mtd_time_random": float(rand_time),
            "extra_mtd_time_fraction": float(extra_time), "meets_rule": passes,
            "ddqn_wait_share": float(np.mean([float(d["outcome_wait"]) / max(float(d["decisions"]), 1) for d, _ in pairs])) if n else None,
        }
    summary = {"git_commit": git_commit(), "rule": rule, "per_training_seed": per_seed,
               "seeds_meeting_rule": better, "proceed_to_ablation_design": better >= rule["min_training_seeds_better"]}
    write_json(OUTPUT / f"summary{('_' + tag) if tag else ''}.json", summary)
    print(json.dumps(summary, indent=2))


# ---------------------------------------------------------------- entry point
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["smoke", "train", "evaluate", "summarise"])
    parser.add_argument("--seed", type=int, help="training seed (train, evaluate)")
    args = parser.parse_args()

    config = load_config()
    require_approval(config)
    os.environ.update({"TF_CPP_MIN_LOG_LEVEL": "2", "MPLBACKEND": "Agg"})
    OUTPUT.mkdir(parents=True, exist_ok=True)

    if args.step == "summarise":
        summarise(config)
        return

    if args.step == "smoke":
        s = config["smoke"]
        env_settings = {**config["environment"], "total_nodes": s["total_nodes"], "finish_time": s["finish_time"]}
        with simulator_workspace("smoke.log"):
            model = train(config, 1, env_settings, s["episodes"], "smoke_")
            evaluate(config, 1, model, env_settings, range(90001, 90001 + s["scenarios"]), "smoke_")
        print("Smoke check written to", OUTPUT, "(execution check only, not a result)")
        return

    if args.seed not in config["training"]["seeds"]:
        sys.exit(f"--seed must be one of {config['training']['seeds']}")
    env_settings = config["environment"]
    model_path = OUTPUT / "models" / f"ddqn_seed{args.seed}.h5"
    with simulator_workspace(f"{args.step}_seed{args.seed}.log"):
        if args.step == "train":
            train(config, args.seed, env_settings, config["training"]["episodes"], "")
        else:
            if not model_path.exists():
                sys.exit(f"Train seed {args.seed} first: {model_path} not found")
            first, count = config["evaluation"]["scenario_seeds"]["first"], config["evaluation"]["scenario_seeds"]["count"]
            evaluate(config, args.seed, model_path, env_settings, range(first, first + count), "")
    print("Done:", args.step, args.seed, "outputs in", OUTPUT)


if __name__ == "__main__":
    main()
