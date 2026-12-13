"""
Extract the numerical data behind the report's empirical figures from artefacts stored in the
repository. Run from the repository root:

    python reproduction/reports/technical_report/scripts/extract_figure_data.py

Writes CSV files to reproduction/reports/technical_report/figures/data/. Every figure that plots
measured values reads one of these files, so figures can be regenerated when the artefacts change.
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parents[1] / "figures" / "data"
sys.path.insert(0, str(ROOT / "reproduction" / "scripts"))
from inspect_batchnorm import batchnorm_layers  # noqa: E402

CHECKPOINT_DIR = ROOT / "experiments/AI_model/models_will/new_models/all_features"
PROBE = ROOT / "reproduction/manifests/observed_state_probe.json"
COMPARISON = ROOT / "reproduction/reports/comparison"


def write(name, header, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)
    print("wrote", OUT / name, f"({len(rows)} rows)")


def batchnorm():
    """Per checkpoint and layer: largest moving variance, share of units at exactly 0, gamma all 1."""
    rows = []
    for path in sorted(CHECKPOINT_DIR.glob("*.h5")):
        label = path.stem.replace("main_network_all_features", "").lstrip("_") or "any-MTD"
        for index, (layer, w) in enumerate(batchnorm_layers(path).items()):
            var, gamma = w["moving_variance"], w["gamma"]
            rows.append([label, index, layer, len(var), f"{float(var.max()):.6g}",
                         f"{float((var == 0).mean()):.4f}", int(bool((gamma == 1.0).all()))])
    write("batchnorm_statistics.csv",
          ["checkpoint", "layer_index", "layer", "units", "max_moving_variance", "zero_variance_share", "gamma_all_one"], rows)


def state_probe():
    """Per input: share of recorded states in which the input is exactly 0, and its range."""
    probe = json.loads(PROBE.read_text())
    rows = []
    for group in ("static", "time_series"):
        for name, s in probe["input_features"][group].items():
            rows.append([name, group, f"{s['fraction_zero']:.4f}", s["distinct_values"], f"{s['min']:.6g}",
                         f"{s['mean']:.6g}", f"{s['max']:.6g}"])
    write("state_probe_inputs.csv", ["feature", "branch", "fraction_zero", "distinct_values", "min", "mean", "max"], rows)
    write("state_probe_summary.csv", ["states", "trials", "greedy_action_0", "q_value_abs_max"],
          [[probe["states"], probe["trials"], probe["greedy_action_counts"]["0"], probe["q_value_abs_max"]]])


def reproduction():
    """Historical against reproduced means at each checkpoint, for every interval with a comparison file."""
    rows = []
    for interval in (50, 100, 200):
        path = COMPARISON / f"i{interval}n150__compat_adapted_reproduction.csv"
        with open(path, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                rows.append([interval, r["checkpoint"], r["metric"], r["historical_n"], r["historical_mean"],
                             r["reproduced_n"], r["reproduced_mean"], r["diff_ci95_low"], r["diff_ci95_high"],
                             int(r["interpretation"].startswith("consistent"))])
    write("reproduction_comparison.csv",
          ["interval", "checkpoint", "metric", "historical_n", "historical_mean", "reproduced_n", "reproduced_mean",
           "diff_ci95_low", "diff_ci95_high", "consistent"], rows)


def plot_tables():
    """Whitespace-separated tables in the shape pgfplots reads directly, built from the CSV files above."""
    import pandas as pd

    bn = pd.read_csv(OUT / "batchnorm_statistics.csv")
    wide = bn.pivot(index="layer_index", columns="checkpoint", values="zero_variance_share")
    wide.columns = [c.replace("-", "") for c in wide.columns]
    wide.reset_index().to_csv(OUT / "bn_zero_share.dat", sep=" ", index=False)

    probe = pd.read_csv(OUT / "state_probe_inputs.csv").reset_index().rename(columns={"index": "position"})
    probe["label"] = probe["feature"].str.replace("_", "-", regex=False)
    probe[["position", "label", "fraction_zero"]].to_csv(OUT / "probe_zero.dat", sep=" ", index=False)

    rep = pd.read_csv(OUT / "reproduction_comparison.csv")
    rep = rep[rep["checkpoint"] == 0.25].copy()
    order = list(dict.fromkeys(rep["metric"]))
    rep["position"] = rep["metric"].map(order.index)
    base = rep["historical_mean"].abs()
    rep["rel_diff_pct"] = 100 * (rep["reproduced_mean"] - rep["historical_mean"]) / base
    rep["rel_ci_plus"] = 100 * rep["diff_ci95_high"] / base - rep["rel_diff_pct"]
    rep["rel_ci_minus"] = rep["rel_diff_pct"] - 100 * rep["diff_ci95_low"] / base
    for interval, part in rep.groupby("interval"):
        part[["position", "metric", "rel_diff_pct", "rel_ci_plus", "rel_ci_minus", "reproduced_n", "historical_n"]] \
            .to_csv(OUT / f"reproduction_rel_i{interval}.dat", sep=" ", index=False)
    print("wrote plot tables")


if __name__ == "__main__":
    batchnorm()
    state_probe()
    reproduction()
    plot_tables()
