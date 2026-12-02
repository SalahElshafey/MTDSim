"""
Compare newly generated trials with a stored historical CSV, per compromise checkpoint.

Historical rows carry no trial id. Within one trial the MEF and final-state columns are
identical, so consecutive rows sharing them form a trial, and a row's position in that
group is its checkpoint (0.05, 0.1, 0.15, 0.2, 0.25; a trial stops early if it never
reached a checkpoint).
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

CHECKPOINTS = (0.05, 0.1, 0.15, 0.2, 0.25)
METRICS = ("ASR", "time_to_compromise", "host_compromise_ratio", "MEF", "attack_path_exposure", "ROA", "risk",
           "shortest_path_variability", "total_number_of_ports")
TRIAL_KEYS = ("MEF", "attack_path_exposure", "ROA", "risk", "total_number_of_ports")


def segment_trials(frame):
    """Adds trial_id and checkpoint columns to rows in historical (append) order."""
    frame = frame.reset_index(drop=True).copy()
    keys = frame[list(TRIAL_KEYS)].astype(float)
    new_group = keys.ne(keys.shift()).any(axis=1)
    frame["trial_id"] = new_group.cumsum() - 1
    position = frame.groupby("trial_id").cumcount()
    # identical final-state values in two adjacent trials would merge them; split on overflow
    frame["trial_id"] = frame["trial_id"].astype(str) + "_" + (position // len(CHECKPOINTS)).astype(str)
    position = frame.groupby("trial_id").cumcount()
    frame["checkpoint"] = position.map(lambda i: CHECKPOINTS[i])
    return frame


def load_reproduced(category, config_short):
    rows, trials = [], []
    for result_path in sorted((common.RESULTS_ROOT / category).glob(f"{config_short}_*/result.json")):
        result = common.read_json(result_path)
        if result.get("termination_reason") != "simulation_returned":
            continue
        trial_id = result_path.parent.name
        trials.append(result)
        for index, row in enumerate(result["historical_schema_rows"]):
            rows.append({**row, "trial_id": trial_id, "checkpoint": CHECKPOINTS[index]})
    return pd.DataFrame(rows), trials


def welch_interval(a, b):
    """95% normal-approximation interval for mean(b) - mean(a)."""
    se = math.sqrt(np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b))
    difference = np.mean(b) - np.mean(a)
    return difference - 1.96 * se, difference + 1.96 * se


def _interpret(hist_mean, repro_mean, low, high):
    if math.isclose(hist_mean, repro_mean, rel_tol=1e-9, abs_tol=1e-12):
        return "consistent (equal within floating-point tolerance)"
    return "consistent (95% interval includes 0)" if low <= 0 <= high else "differs (95% interval excludes 0)"


def compare(historical, reproduced):
    records = []
    for checkpoint in CHECKPOINTS:
        hist = historical[historical["checkpoint"] == checkpoint]
        repro = reproduced[reproduced["checkpoint"] == checkpoint]
        for metric in METRICS:
            a = hist[metric].astype(float).to_numpy()
            b = repro[metric].astype(float).to_numpy()
            if len(a) < 2 or len(b) < 2:
                records.append({"checkpoint": checkpoint, "metric": metric, "historical_n": len(a), "reproduced_n": len(b), "interpretation": "not comparable: too few rows"})
                continue
            low, high = welch_interval(a, b)
            hist_mean, repro_mean = float(a.mean()), float(b.mean())
            pooled = math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
            records.append({
                "checkpoint": checkpoint, "metric": metric, "historical_n": len(a), "historical_mean": hist_mean,
                "historical_std": float(a.std(ddof=1)), "reproduced_n": len(b), "reproduced_mean": repro_mean,
                "reproduced_std": float(b.std(ddof=1)), "absolute_difference": repro_mean - hist_mean,
                "relative_difference": (repro_mean - hist_mean) / abs(hist_mean) if hist_mean else float("nan"),
                "standardised_difference": (repro_mean - hist_mean) / pooled if pooled else 0.0,
                "diff_ci95_low": low, "diff_ci95_high": high,
                "interpretation": _interpret(hist_mean, repro_mean, low, high),
            })
    return pd.DataFrame(records)


def reach_rates(frame):
    trials = frame["trial_id"].nunique()
    return {c: frame[frame["checkpoint"] == c]["trial_id"].nunique() / trials for c in CHECKPOINTS}


def to_markdown(table):
    columns = list(table.columns)
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for _, row in table.iterrows():
        lines.append("| " + " | ".join(f"{row[c]:.4g}" if isinstance(row[c], float) else str(row[c]) for c in columns) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--category", default="compat_adapted_reproduction")
    args = parser.parse_args()
    config = common.load_config(args.config)
    if not config.get("historical_csv"):
        raise SystemExit(f"{args.config} has no historical results to compare with")

    historical = segment_trials(pd.read_csv(common.REPO_ROOT / config["historical_csv"]))
    historical["total_number_of_ports"] = historical["total_number_of_ports"].astype(float)
    reproduced, trials = load_reproduced(args.category, config["short"])
    if reproduced.empty:
        raise SystemExit("no completed reproduced trials found")

    table = compare(historical, reproduced)
    out_dir = common.REPRO_ROOT / "reports" / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{config['short']}__{args.category}"
    table.to_csv(out_dir / f"{stem}.csv", index=False)
    hist_reach, repro_reach = reach_rates(historical), reach_rates(reproduced)
    executed = [t["trial_metrics"]["mtd_operations_executed"] for t in trials if "trial_metrics" in t]
    names = ("CompleteTopologyShuffle", "IPShuffle", "OSDiversity", "ServiceDiversity")
    chosen_means = {
        names[int(a) - 1]: float(np.mean([t["tracer"]["actions"].get(a, 0) for t in trials])) for a in ("1", "2", "3", "4")
    }
    executed_means = {
        n: float(np.mean([t["trial_metrics"]["mtd_operations_by_name"].get(n, 0) for t in trials])) for n in names
    }
    decisions = [t["tracer"]["decisions"] for t in trials]
    action_zero = [t["tracer"]["actions"].get("0", 0) for t in trials]
    branches = sorted({b for t in trials for b in t["tracer"]["branches"]})
    summary = {
        "config": config["name"], "category": args.category, "historical_csv": config["historical_csv"],
        "historical_trials": int(historical["trial_id"].nunique()), "reproduced_trials": len(trials),
        "checkpoint_reach_rate_historical": hist_reach, "checkpoint_reach_rate_reproduced": repro_reach,
        "reproduced_mean_mtd_operations": float(np.mean(executed)) if executed else None,
        "reproduced_mean_decisions": float(np.mean(decisions)), "reproduced_mean_action_zero_decisions": float(np.mean(action_zero)),
        "reproduced_action_selection_branches": branches, "mean_chosen_by_technique": chosen_means,
        "mean_executed_by_technique": executed_means,
        "metrics_consistent": int((table["interpretation"].str.startswith("consistent")).sum()),
        "metrics_different": int((table["interpretation"].str.startswith("differs")).sum()),
    }
    common.write_json(out_dir / f"{stem}__summary.json", summary)
    compact = table[["checkpoint", "metric", "historical_mean", "reproduced_mean", "absolute_difference", "relative_difference", "interpretation"]]
    (out_dir / f"{stem}.md").write_text(to_markdown(compact) + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
