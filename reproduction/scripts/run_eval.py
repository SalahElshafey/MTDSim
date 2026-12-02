"""
Run one evaluation trial of a saved MTDShield checkpoint through experiments/run.py::mtd_ai_simulation.

The parent process enforces a wall-clock timeout and writes the run manifest. The child moves into
a scratch folder inside the run folder, so the simulator's relative-path writes (snapshots, results)
never touch the repository.

Recording happens from outside the simulator:
  * choose_action is replaced by a copy that uses the same random numbers in the same order
    (checked by tests/test_action_selection.py) and records every decision.
  * execute_ai_model is wrapped to capture its result, to pass a non-default epsilon, and to switch
    on corrections when --corrections is given.

Examples:
  python run_eval.py --config faithful_interval200_150n --category compat_adapted_reproduction --seed 1 --epsilon 1.0
  python run_eval.py --config faithful_interval200_150n --category diagnostic_greedy --seed 1 --epsilon 0 --stall-limit 1000
  python run_eval.py --config faithful_interval200_150n --category corrected_greedy --seed 1 --epsilon 0 --corrections all
"""
import argparse
import collections
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

STRATEGY_MODULES = {
    "CompleteTopologyShuffle": "mtdnetwork.mtd.completetopologyshuffle",
    "IPShuffle": "mtdnetwork.mtd.ipshuffle",
    "OSDiversity": "mtdnetwork.mtd.osdiversity",
    "ServiceDiversity": "mtdnetwork.mtd.servicediversity",
}
STALL_EXIT_CODE = 42
HEARTBEAT_EVERY = 250


class BoundedWriter:
    """Text sink that stops writing after max_bytes; the simulator prints every decision."""

    def __init__(self, path, max_bytes):
        self._fh = open(path, "w", encoding="utf-8", errors="replace")
        self._left = max_bytes
        self.dropped = 0

    def write(self, text):
        if self._left <= 0:
            self.dropped += len(text)
            return len(text)
        chunk = text[: self._left]
        self._fh.write(chunk)
        self._left -= len(chunk)
        if len(chunk) < len(text):
            self._fh.write("\n[output truncated by BoundedWriter]\n")
        self._fh.flush()
        return len(text)

    def flush(self):
        self._fh.flush()

    def isatty(self):
        return False


class StallDetected(Exception):
    pass


class DecisionTracer:
    def __init__(self, out_dir, max_trace, stall_limit, log_q):
        import numpy as np

        self.np = np
        self.out_dir = Path(out_dir)
        self.max_trace = max_trace
        self.stall_limit = stall_limit
        self.log_q = log_q
        self.op = None
        self.last_state = None
        self.last_series = None
        self.decisions = 0
        self.actions = collections.Counter()
        self.branches = collections.Counter()
        self.same_time_run = 0
        self.max_same_time_run = 0
        self.last_now = None
        self.first_decision_time = None
        self.recent = collections.deque(maxlen=25)
        self.feature_samples = []
        self._trace = open(self.out_dir / "decision_trace.jsonl", "w", encoding="utf-8")

    def choose_action(self, state, time_series, main_network, action_size, epsilon):
        """Replica of mtdnetwork.mtdai.mtd_ai.choose_action with recording added."""
        np = self.np
        s = state.reshape((1, -1))
        t = time_series.reshape((1, -1))
        draw = np.random.rand()
        q_values = None
        if draw <= epsilon:
            if self.log_q:  # inference draws no random numbers, so the sequence is unchanged
                q_values = main_network.predict([s, t], verbose=0)[0]
            action = random.randrange(action_size)
            branch = "random"
        else:
            q_values = main_network.predict([s, t], verbose=0)[0]
            action = int(np.argmax(q_values))
            branch = "greedy"
        self._record(draw, epsilon, branch, action, q_values, state, time_series)
        return action

    def _record(self, draw, epsilon, branch, action, q_values, state, time_series):
        now = float(self.op.env.now) if self.op is not None else None
        self.decisions += 1
        self.actions[int(action)] += 1
        self.branches[branch] += 1
        self.first_decision_time = now if self.first_decision_time is None else self.first_decision_time
        self.same_time_run = self.same_time_run + 1 if now == self.last_now else 0
        self.max_same_time_run = max(self.max_same_time_run, self.same_time_run)
        self.last_now = now
        entry = {
            "step": self.decisions, "sim_time": now, "epsilon": epsilon, "draw": float(draw), "branch": branch,
            "action": int(action), "q_values": None if q_values is None else [float(v) for v in q_values],
            "same_time_run": self.same_time_run,
        }
        self.recent.append(entry)
        if self.decisions <= self.max_trace:
            self._trace.write(json.dumps(entry) + "\n")
            self._trace.flush()
        if len(self.feature_samples) < 200 and self.same_time_run == 0:
            self.feature_samples.append(
                {"sim_time": now, "static": [float(v) for v in state], "time_series": [float(v) for v in time_series]}
            )
        if self.decisions % HEARTBEAT_EVERY == 0:
            self.heartbeat()
        if self.stall_limit and self.same_time_run >= self.stall_limit:
            self.heartbeat()
            raise StallDetected(f"{self.same_time_run} consecutive decisions at sim_time={now}")

    def heartbeat(self):
        common.write_json(self.out_dir / "heartbeat.json", self.summary())

    def summary(self):
        return {
            "updated_at": common.utc_iso(), "decisions": self.decisions, "actions": dict(self.actions),
            "branches": dict(self.branches), "last_sim_time": self.last_now,
            "first_decision_time": self.first_decision_time, "current_same_time_run": self.same_time_run,
            "max_same_time_run": self.max_same_time_run, "recent": list(self.recent),
        }


def _trial_metrics(evaluation, network_total):
    """Quantities beyond the historical CSV columns, kept separate from them."""
    mtd = evaluation._mtd_record
    attack = evaluation._attack_record
    out = {"mtd_operations_executed": int(len(mtd)), "attack_record_rows": int(len(attack))}
    if len(mtd):
        out["mtd_operations_by_name"] = {str(k): int(v) for k, v in mtd["name"].value_counts().items()}
        out["mtd_total_duration"] = float(mtd["duration"].sum())
        out["first_mtd_start"] = float(mtd["start_time"].min())
        out["last_mtd_finish"] = float(mtd["finish_time"].max())
    if len(attack):
        out["attack_events_by_name"] = {str(k): int(v) for k, v in attack["name"].value_counts().items()}
        out["last_attack_finish_time"] = float(attack["finish_time"].max())
    compromised = evaluation.compromised_num()
    out["corrected_definitions"] = {
        "final_hcr_total_hosts": {
            "definition": "unique compromised hosts / total configured hosts, whole trial",
            "value": compromised / network_total,
        },
        "sim_time_to_checkpoint": _time_to_checkpoints(attack, network_total),
    }
    out["compromised_hosts"] = int(compromised)
    return out


def _time_to_checkpoints(attack, network_total):
    result = {
        "definition": "first attack-record finish_time with cumulative compromised hosts >= ratio * total hosts",
        "values": {},
    }
    if "cumulative_compromised_hosts" not in attack.columns or len(attack) == 0:
        return result
    for ratio in (0.05, 0.1, 0.15, 0.2, 0.25):
        reached = attack[attack["cumulative_compromised_hosts"] >= ratio * network_total]
        result["values"][str(ratio)] = None if len(reached) == 0 else float(reached["finish_time"].min())
    return result


def child(args):
    config = common.load_config(args.config)
    out_dir = Path(args.out).resolve()
    scratch = out_dir / "cwd"
    (scratch / "experimental_data" / "results").mkdir(parents=True, exist_ok=True)
    (scratch / "experimental_data" / "plots").mkdir(parents=True, exist_ok=True)
    (scratch / "snapshots").mkdir(parents=True, exist_ok=True)
    model_path = common.resolve_model(args.model or config["model"])
    os.chdir(scratch)
    sys.path[:0] = [str(common.REPO_ROOT), str(common.REPO_ROOT / "experiments")]
    sys.stdout = BoundedWriter(out_dir / "stdout_simulator.log", args.max_stdout)

    import numpy as np
    import tensorflow as tf

    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    import importlib
    import inspect

    import run as original_run  # experiments/run.py
    from mtdnetwork.operation import mtd_ai_operation as operation_module

    corrections = common.parse_corrections(args.corrections)
    if corrections and "corrections" not in inspect.signature(original_run.execute_ai_model).parameters:
        raise SystemExit("--corrections needs a version of experiments/run.py that accepts them (branch pilot/no-action-fix)")

    tracer = DecisionTracer(out_dir, args.max_trace, args.stall_limit, args.log_q)
    original_observe = operation_module.MTDAIOperation.get_state_and_time_series

    def observing(self):
        tracer.op = self
        return original_observe(self)

    operation_module.MTDAIOperation.get_state_and_time_series = observing
    operation_module.choose_action = tracer.choose_action

    captured = {}
    original_execute = original_run.execute_ai_model

    strategies = [
        getattr(importlib.import_module(STRATEGY_MODULES[name]), name) for name in config["mtd_strategies"]
    ]

    def capturing_execute(**kwargs):
        # See common.COMPATIBILITY_ADAPTATIONS.
        kwargs["custom_strategies"] = strategies
        kwargs["static_degrade_factor"] = config["static_degrade_factor"]
        if args.epsilon != common.HISTORICAL_EPSILON:
            kwargs["epsilon"] = args.epsilon
        if corrections:
            kwargs["corrections"] = corrections
        captured["kwargs"] = {k: repr(v) for k, v in kwargs.items()}
        captured["evaluation"] = original_execute(**kwargs)
        return captured["evaluation"]

    original_run.execute_ai_model = capturing_execute

    feature_lists = common.read_json(common.CONFIG_ROOT / "feature_sets.json")[config["features"]]

    status = {"termination_reason": None, "error": None, "rows": []}
    started = time.time()
    try:
        status["rows"] = original_run.mtd_ai_simulation(
            feature_lists, "trial", str(model_path), 0, config["finish_time"], config["total_nodes"],
            new_network=True, mtd_interval=[config["mtd_interval"]], network_size=[config["network_size_label"]],
            custom_strategies=strategies, static_degrade_factor=config["static_degrade_factor"],
            attacker_sensitivity=config["attacker_sensitivity"],
        )
        status["termination_reason"] = "simulation_returned"
        exit_code = 0
    except StallDetected as exc:
        status["termination_reason"] = "stall_detected"
        status["error"] = str(exc)
        exit_code = STALL_EXIT_CODE
    except Exception:
        import traceback

        status["termination_reason"] = "exception"
        status["error"] = traceback.format_exc()
        exit_code = 1

    tracer.heartbeat()
    op = tracer.op
    result = {
        "seed": args.seed, "epsilon": args.epsilon, "wall_seconds_simulation": time.time() - started,
        "termination_reason": status["termination_reason"], "error": status["error"],
        "historical_schema_rows": status["rows"], "tracer": tracer.summary(),
        "execute_ai_model_kwargs": captured.get("kwargs"),
        "feature_samples": tracer.feature_samples,
    }
    if op is not None:
        result["final_sim_time"] = float(op.env.now)
        result["end_event_triggered"] = bool(op.end_event.triggered)
        result["attack_type_map"] = op.attack_dict
    if "evaluation" in captured and captured["evaluation"] is not None:
        result["trial_metrics"] = _trial_metrics(captured["evaluation"], config["total_nodes"])
    common.write_json(out_dir / "result.json", result)
    sys.stdout.flush()
    return exit_code


def parent(args):
    config = common.load_config(args.config)
    common.check_category(args.category)
    corrections = common.parse_corrections(args.corrections)
    model_path = common.resolve_model(args.model or config["model"])
    if not model_path.exists():
        raise SystemExit(f"model not found: {model_path}")
    run_id = f"{config['short']}_e{args.epsilon:g}_s{args.seed}_{common.utc_stamp()}"  # kept short for the Windows path limit
    out_dir = Path(args.out) if args.out else common.RESULTS_ROOT / args.category / run_id
    out_dir.mkdir(parents=True, exist_ok=False)

    manifest = {
        "run_id": run_id, "config_name": config["name"], "category": args.category, "started_at": common.utc_iso(), "git": common.git_info(),
        "python": common.python_info(), "environment_lock": str(common.REPRO_ROOT / "environment" / "requirements.lock.txt"),
        "model_path": str(model_path), "model_sha256": common.sha256_file(model_path), "seed": args.seed,
        "network_nodes": config["total_nodes"], "simulation_horizon": config["finish_time"],
        "mtd_interval": config["mtd_interval"], "attacker_configuration": config["attacker"],
        "epsilon": args.epsilon, "reward_configuration": "not computed: evaluation only, no training or reward call",
        "evaluation_settings": config, "termination_condition": config["termination"],
        "wall_clock_timeout_seconds": args.timeout, "stall_limit": args.stall_limit,
        "command": sys.argv, "compatibility_adaptations": common.COMPATIBILITY_ADAPTATIONS,
        "corrections": corrections,
    }
    common.write_json(out_dir / "manifest.json", manifest)

    env = dict(os.environ)
    env.update({"TF_CPP_MIN_LOG_LEVEL": "2", "TF_ENABLE_ONEDNN_OPTS": "0", "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONIOENCODING": "utf-8", "CUDA_VISIBLE_DEVICES": "-1", "TF_NUM_INTRAOP_THREADS": "1",
                "TF_NUM_INTEROP_THREADS": "1", "MPLBACKEND": "Agg"})
    command = [
        sys.executable, str(Path(__file__).resolve()), "--child", "--config", args.config, "--seed", str(args.seed),
        "--epsilon", str(args.epsilon), "--category", args.category, "--out", str(out_dir), "--model", str(model_path),
        "--max-trace", str(args.max_trace), "--stall-limit", str(args.stall_limit), "--max-stdout", str(args.max_stdout),
        "--corrections", args.corrections,
    ] + (["--log-q"] if args.log_q else [])

    started = time.time()
    timed_out = False
    with open(out_dir / "stdout_process.log", "wb") as stdout, open(out_dir / "stderr_process.log", "wb") as stderr:
        process = subprocess.Popen(command, stdout=stdout, stderr=stderr, env=env)
        try:
            exit_code = process.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
            exit_code = process.wait()

    manifest.update({"finished_at": common.utc_iso(), "wall_seconds": time.time() - started, "exit_status": exit_code,
                     "timed_out": timed_out, "output_files": sorted(p.name for p in out_dir.iterdir())})
    if (out_dir / "result.json").exists():
        result = common.read_json(out_dir / "result.json")
        manifest["termination_reason"] = result["termination_reason"]
        manifest["output_metrics_file"] = str(out_dir / "result.json")
    else:
        manifest["termination_reason"] = "wall_clock_timeout" if timed_out else "no_result_written"
    common.write_json(out_dir / "manifest.json", manifest)
    print(json.dumps({k: manifest.get(k) for k in ("run_id", "exit_status", "timed_out", "termination_reason", "wall_seconds")}))
    print(out_dir)
    return 0 if exit_code in (0, STALL_EXIT_CODE) or timed_out else exit_code


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--category", required=True)
    parser.add_argument("--model", default=None, help="Defaults to the config's model")
    parser.add_argument("--epsilon", type=float, default=common.HISTORICAL_EPSILON)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--stall-limit", type=int, default=0, help="Stop after N decisions at one sim time; 0 disables")
    parser.add_argument("--max-trace", type=int, default=2000)
    parser.add_argument("--max-stdout", type=int, default=2_000_000)
    parser.add_argument("--log-q", action="store_true", help="Also record Q-values on the random branch")
    parser.add_argument("--corrections", default="none",
                        help=f"'none' (default, original behaviour), 'all', or a comma-separated subset of {', '.join(common.EVALUATION_CORRECTIONS)}")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    return parser


if __name__ == "__main__":
    arguments = build_parser().parse_args()
    sys.exit(child(arguments) if arguments.child else parent(arguments))
