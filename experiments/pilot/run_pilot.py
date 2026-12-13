"""
MTDShield pilot: train the DDQN with the corrections on, then evaluate it greedily (epsilon 0)
against fixed baselines on the same held-out scenarios.

The script only runs once the config has "approved_by_supervisor": true.
Run from the repository root, in this order:

    python experiments/pilot/run_pilot.py smoke                                 # execution check, 25 nodes
    python experiments/pilot/run_pilot.py train --seed 1 --deploy-cost 0.5      # one model per seed and cost
    python experiments/pilot/run_pilot.py evaluate --seed 1 --deploy-cost 0.5   # DDQN and baselines, same scenarios
    python experiments/pilot/run_pilot.py summarise --deploy-cost 0.5           # paired differences and the pass rule

--config points at another settings file (default: pilot_config.json next to this script).

Outputs (experiments/pilot/output/, not tracked by git), per deployment cost <c>:
    models/ddqn_cost<c>_seed<N>.h5          trained controller
    training_cost<c>_seed<N>.json           one summary per training episode
    evaluation_cost<c>_seed<N>.csv          one row per scenario and policy
    decisions_cost<c>_seed<N>.jsonl         every decision: Q-values, branch, action, outcome
    summary_cost<c>.json                    results per training seed and the pass rule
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
from collections import Counter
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
OUTCOMES = ("wait", "executed", "suspended", "dropped", "abandoned_network_compromised", "executing", "redecide_same_time")
CONTROLLER = "ddqn_greedy"


def load_config(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def require_approval(config):
    if not config.get("approved_by_supervisor"):
        sys.exit("The pilot settings are not approved yet. Agree them with the supervisor, then set "
                 "approved_by_supervisor to true and record the date in approval_note.")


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


def cost_tag(deploy_cost):
    return f"cost{deploy_cost:g}_"


# ---------------------------------------------------------------- training
def train(config, seed, env_settings, episodes, deploy_cost, tag):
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
        model_save_path=str(model_path), episode_summaries=summaries, deploy_cost=deploy_cost,
    )
    write_json(OUTPUT / f"training_{tag}seed{seed}.json", {
        "training_seed": seed, "git_commit": git_commit(), "wall_seconds": time.time() - started,
        "environment": env_settings, "training": t, "deploy_cost": deploy_cost, "episodes": episodes,
        "corrections": config["corrections"], "features": config["features"],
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
    for outcome in OUTCOMES:
        row[f"outcome_{outcome}"] = sum(1 for d in log if d["outcome"] == outcome)
    row["overrides"] = sum(1 for d in log if d["branch"] == "override")
    row["ran_suspended_instead"] = sum(1 for d in log if d["from_suspended"])
    return row


def evaluate(config, seed, model_path, env_settings, scenario_seeds, tag):
    """Every policy runs on every scenario from the same seed, so results are paired by scenario."""
    import run

    rows = []
    with open(OUTPUT / f"decisions_{tag}seed{seed}.jsonl", "w", encoding="utf-8") as decisions:
        for scenario in scenario_seeds:
            for policy, spec in config["evaluation"]["policies"].items():
                seed_everything(scenario)
                started = time.time()
                evaluation = run.execute_ai_model(
                    features=config["features"], start_time=0, finish_time=env_settings["finish_time"],
                    mtd_interval=env_settings["mtd_interval"], scheme="mtd_ai", custom_strategies=strategies(config),
                    total_nodes=env_settings["total_nodes"], new_network=True, epsilon=spec.get("epsilon", 0.0),
                    attacker_sensitivity=env_settings["attacker_sensitivity"], model_path=str(model_path),
                    static_degrade_factor=env_settings["static_degrade_factor"], corrections=config["corrections"],
                    baseline=spec.get("baseline"),
                )
                rows.append({"training_seed": seed, "scenario_seed": scenario, "policy": policy,
                             "wall_seconds": round(time.time() - started, 2),
                             **trial_metrics(evaluation, env_settings["total_nodes"])})
                for entry in evaluation.decision_log:
                    decisions.write(json.dumps({"training_seed": seed, "scenario_seed": scenario, "policy": policy, **entry}) + "\n")
    rows_path = OUTPUT / f"evaluation_{tag}seed{seed}.csv"
    with open(rows_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows_path


# ---------------------------------------------------------------- summary
def paired_difference(pairs, metric, confidence):
    """Mean of (controller - baseline) over scenarios, with a t confidence interval."""
    import numpy as np
    from scipy import stats

    diff = np.array([float(c[metric]) - float(b[metric]) for c, b in pairs])
    n = len(diff)
    if n < 2:
        return {"n": n, "mean": float(diff.mean()) if n else None, "ci": [None, None]}
    half = stats.t.ppf(0.5 + confidence / 2, n - 1) * diff.std(ddof=1) / np.sqrt(n)
    return {"n": n, "mean": float(diff.mean()), "ci": [float(diff.mean() - half), float(diff.mean() + half)]}


def greedy_behaviour(decisions_path):
    """How the controller's own (greedy) choices are spread over actions: a constant policy ignores its inputs."""
    counts = Counter()
    with open(decisions_path, encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            if d["policy"] == CONTROLLER and d["branch"] == "greedy":
                counts[d["action"]] += 1
    total = sum(counts.values())
    return {"greedy_decisions": total, "action_shares": {a: counts[a] / total for a in sorted(counts)} if total else {},
            "modal_action_share": max(counts.values()) / total if total else None}


def summarise(config, tag):
    import numpy as np

    rule = config["decision_rule"]
    reference = rule["must_beat"]
    per_seed, passing = {}, 0
    for path in sorted(OUTPUT.glob(f"evaluation_{tag}seed*.csv")):
        with open(path, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        seed = rows[0]["training_seed"]
        by = {(r["scenario_seed"], r["policy"]): r for r in rows}
        scenarios = sorted({r["scenario_seed"] for r in rows})
        policies = sorted({r["policy"] for r in rows})
        result = {"policies": {}, "versus": {}}
        for policy in policies:
            mine = [by[(s, policy)] for s in scenarios if (s, policy) in by]
            result["policies"][policy] = {
                "scenarios": len(mine),
                "mean_hcr_at_horizon": float(np.mean([float(r["hcr_total_at_horizon"]) for r in mine])),
                "mean_mtd_time": float(np.mean([float(r["mtd_total_duration"]) for r in mine])),
                "mean_mtds_executed": float(np.mean([float(r["mtds_executed"]) for r in mine])),
                "mean_wait_share": float(np.mean([float(r["outcome_wait"]) / max(float(r["decisions"]), 1) for r in mine])),
            }
        for other in policies:
            if other == CONTROLLER:
                continue
            pairs = [(by[(s, CONTROLLER)], by[(s, other)]) for s in scenarios if (s, CONTROLLER) in by and (s, other) in by]
            result["versus"][other] = {
                "hcr_difference": paired_difference(pairs, "hcr_total_at_horizon", rule["confidence"]),
                "mtd_time_difference": paired_difference(pairs, "mtd_total_duration", rule["confidence"]),
            }
        behaviour = greedy_behaviour(OUTPUT / f"decisions_{tag}seed{seed}.jsonl")
        versus = result["versus"][reference]
        reference_time = result["policies"][reference]["mean_mtd_time"]
        extra_time = versus["mtd_time_difference"]["mean"] / reference_time if reference_time else float("nan")
        checks = {
            "fewer_compromised_than_" + reference: bool(versus["hcr_difference"]["ci"][1] is not None
                                                        and versus["hcr_difference"]["ci"][1] < 0),
            "extra_mtd_time_within_limit": bool(extra_time <= rule["max_extra_mtd_time_fraction"]),
            "decisions_depend_on_state": bool(behaviour["modal_action_share"] is not None
                                              and behaviour["modal_action_share"] <= rule["max_modal_action_share"]),
        }
        result.update({"greedy_behaviour": behaviour, "extra_mtd_time_fraction": float(extra_time),
                       "checks": checks, "passes": all(checks.values())})
        passing += result["passes"]
        per_seed[seed] = result
    summary = {"git_commit": git_commit(), "rule": rule, "per_training_seed": per_seed, "seeds_passing": passing,
               "proceed_to_feature_study": passing >= rule["min_training_seeds_passing"]}
    write_json(OUTPUT / f"summary_{tag.rstrip('_')}.json", summary)
    print(json.dumps(summary, indent=2))


# ---------------------------------------------------------------- entry point
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["smoke", "train", "evaluate", "summarise"])
    parser.add_argument("--seed", type=int, help="training seed (train, evaluate)")
    parser.add_argument("--deploy-cost", type=float, help="reward charged per deployment (default: the config's deploy_cost)")
    parser.add_argument("--config", type=Path, default=PILOT_DIR / "pilot_config.json")
    args = parser.parse_args()

    config = load_config(args.config)
    require_approval(config)
    os.environ.update({"TF_CPP_MIN_LOG_LEVEL": "2", "MPLBACKEND": "Agg"})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    deploy_cost = config["training"]["deploy_cost"] if args.deploy_cost is None else args.deploy_cost
    tag = cost_tag(deploy_cost)

    if args.step == "summarise":
        summarise(config, tag)
        return

    if args.step == "smoke":
        s = config["smoke"]
        env_settings = {**config["environment"], "total_nodes": s["total_nodes"], "finish_time": s["finish_time"]}
        with simulator_workspace("smoke.log"):
            model = train(config, 1, env_settings, s["episodes"], deploy_cost, "smoke_" + tag)
            evaluate(config, 1, model, env_settings, range(90001, 90001 + s["scenarios"]), "smoke_" + tag)
        print("Smoke check written to", OUTPUT, "(execution check only, not a result)")
        return

    if args.seed not in config["training"]["seeds"]:
        sys.exit(f"--seed must be one of {config['training']['seeds']}")
    env_settings = config["environment"]
    model_path = OUTPUT / "models" / f"ddqn_{tag}seed{args.seed}.h5"
    with simulator_workspace(f"{args.step}_{tag}seed{args.seed}.log"):
        if args.step == "train":
            train(config, args.seed, env_settings, config["training"]["episodes"], deploy_cost, tag)
        else:
            if not model_path.exists():
                sys.exit(f"Train seed {args.seed} with deploy cost {deploy_cost:g} first: {model_path} not found")
            first, count = config["evaluation"]["scenario_seeds"]["first"], config["evaluation"]["scenario_seeds"]["count"]
            evaluate(config, args.seed, model_path, env_settings, range(first, first + count), tag)
    print("Done:", args.step, "seed", args.seed, "deploy cost", deploy_cost, "outputs in", OUTPUT)


if __name__ == "__main__":
    main()
