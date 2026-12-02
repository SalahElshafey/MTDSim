"""
Print one line per run, and an average per category, so runs in different categories can be compared.

Example:
  python summarise_runs.py cmp_old_random cmp_old_greedy cmp_new_random cmp_new_greedy --config faithful_interval200_150n
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def load_run(manifest_path):
    manifest = common.read_json(manifest_path)
    result_path = manifest_path.parent / "result.json"
    result = common.read_json(result_path) if result_path.exists() else {}
    tracer, metrics = result.get("tracer", {}), result.get("trial_metrics", {})
    actions = {int(k): v for k, v in tracer.get("actions", {}).items()}
    return {
        "seed": manifest.get("seed"),
        "config": manifest.get("config_name"),
        "ended": manifest.get("termination_reason") or "running or failed",
        "time": result.get("final_sim_time"),
        "decisions": tracer.get("decisions"),
        "actions": actions,
        "mtds": metrics.get("mtd_operations_executed"),
        "compromised": metrics.get("compromised_hosts"),
    }


def action_shares(actions):
    total = sum(actions.values())
    if not total:
        return "-"
    return " ".join(f"{a}:{100 * actions.get(a, 0) / total:.0f}%" for a in range(5))


def mean(values):
    values = [v for v in values if v is not None]
    return f"{statistics.mean(values):.1f}" if values else "-"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("categories", nargs="+")
    parser.add_argument("--config", default=None, help="Only runs made with this config")
    args = parser.parse_args()

    for category in args.categories:
        runs = [load_run(p) for p in sorted((common.RESULTS_ROOT / category).glob("*/manifest.json"))]
        runs = [r for r in runs if args.config is None or r["config"] == args.config]
        runs.sort(key=lambda r: r["seed"])
        print(f"\n== {category}: {len(runs)} runs")
        for r in runs:
            print(f"seed {r['seed']:>4} | {r['ended']:<20} | time {r['time']} | decisions {r['decisions']} "
                  f"| actions {action_shares(r['actions'])} | MTDs {r['mtds']} | hosts compromised {r['compromised']}")
        if runs:
            combined = {}
            for r in runs:
                for a, n in r["actions"].items():
                    combined[a] = combined.get(a, 0) + n
            print(f"average      | time {mean([r['time'] for r in runs])} | decisions {mean([r['decisions'] for r in runs])} "
                  f"| actions {action_shares(combined)} | MTDs {mean([r['mtds'] for r in runs])} "
                  f"| hosts compromised {mean([r['compromised'] for r in runs])}")


if __name__ == "__main__":
    main()
