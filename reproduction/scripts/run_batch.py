"""Run many seeded trials of run_eval.py in parallel, each with its own timeout."""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

RUN_EVAL = str(Path(__file__).resolve().parent / "run_eval.py")


def one_trial(args, seed):
    command = [
        sys.executable, RUN_EVAL, "--config", args.config, "--category", args.category, "--seed", str(seed),
        "--epsilon", str(args.epsilon), "--timeout", str(args.timeout), "--stall-limit", str(args.stall_limit),
        "--corrections", args.corrections,
    ] + (["--model", args.model] if args.model else [])
    done = subprocess.run(command, capture_output=True, text=True)
    first_line = done.stdout.splitlines()[0] if done.stdout else ""
    try:
        return seed, json.loads(first_line)
    except json.JSONDecodeError:
        return seed, {"exit_status": done.returncode, "termination_reason": "runner_failed", "stderr": done.stderr[-500:]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--category", required=True)
    parser.add_argument("--model", default=None, help="Defaults to the config's model")
    parser.add_argument("--epsilon", type=float, default=1.0)
    parser.add_argument("--corrections", default="none", help="Passed to run_eval.py")
    parser.add_argument("--start-seed", type=int, default=1001)
    parser.add_argument("--trials", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--stall-limit", type=int, default=0)
    args = parser.parse_args()

    # Fail once here rather than once per trial.
    common.check_category(args.category)
    common.parse_corrections(args.corrections)

    seeds = range(args.start_seed, args.start_seed + args.trials)
    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, (seed, outcome) in enumerate(pool.map(lambda s: one_trial(args, s), seeds), start=1):
            bad = outcome.get("exit_status") != 0
            failures += bad
            if bad or index % 10 == 0:
                print(f"{index}/{args.trials} seed={seed} {outcome}", flush=True)
    print(f"finished trials={args.trials} failures={failures}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
