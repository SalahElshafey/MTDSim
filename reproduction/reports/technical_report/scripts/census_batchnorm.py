"""
Census of Batch Normalization statistics across every saved checkpoint in the repository.

For each .h5 file under experiments/AI_model, counts the BatchNormalization units whose stored
moving variance is exactly zero. Reads the stored weights only (h5py); nothing is loaded into
TensorFlow, trained or simulated. Writes evidence/batchnorm_census.csv and prints a summary.

    python scripts/census_batchnorm.py
"""
import csv
import hashlib
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[2]
MODELS = ROOT / "experiments" / "AI_model"
# Tay's checkpoint as evaluated greedily by Labouchardiere (data/mtdshield on branch main).
REFERENCE_SHA256 = "8ab379779679075aff036ace8b34d31e3eeadc0e933dc3b42f7441efe06deb73"


def zero_variance_units(path):
    zero = total = 0
    with h5py.File(path, "r") as fh:
        def visit(name, obj):
            nonlocal zero, total
            if isinstance(obj, h5py.Dataset) and name.split("/")[-1].split(":")[0] == "moving_variance":
                values = obj[()]
                zero += int(np.count_nonzero(values == 0))
                total += int(values.size)
        fh.visititems(visit)
    return zero, total


def main():
    rows = []
    for path in sorted(MODELS.rglob("*.h5")):
        zero, total = zero_variance_units(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append({"checkpoint": str(path.relative_to(ROOT)), "sha256": digest,
                     "zero_variance_units": zero, "bn_units": total,
                     "zero_share": f"{zero / total:.4f}" if total else "",
                     "greedy_reference": int(digest == REFERENCE_SHA256)})
    out = HERE / "evidence" / "batchnorm_census.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    affected = [r for r in rows if r["zero_variance_units"] > 0]
    shares = [float(r["zero_share"]) for r in affected]
    print(f"{len(rows)} checkpoints; {len(affected)} with zero-variance units "
          f"({min(shares):.1%} to {max(shares):.1%} of units)")
    for r in rows:
        if r["greedy_reference"]:
            print(f"reference checkpoint {r['checkpoint']}: {r['zero_variance_units']}/{r['bn_units']} units")
    print(f"written to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
