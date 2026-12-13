"""
Diagnostic for the ip_variability input (finding F-11). Run from the repository root:

    python reproduction/reports/technical_report/scripts/diagnose_ip_variability.py [--seeds 1 2 3 4 5]

For a fresh 50-host network it measures ip_variability with the shared measurement code
(mtdnetwork/mtdai/observation.py) at these points:
  before any MTD; straight after an IPShuffle; again with no further change; after a
  CompleteTopologyShuffle; after a second IPShuffle; and after OS diversity (which changes no address).
It also reports the lengths of the two address lists being compared and the share of host
addresses that actually changed, so the measured value can be checked against what happened.
No controller, model or training is involved.
"""
import argparse
import csv
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT)]
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np  # noqa: E402

from mtdnetwork.component.adversary import Adversary  # noqa: E402
from mtdnetwork.component.time_network import TimeNetwork  # noqa: E402
from mtdnetwork.data.constants import ATTACKER_THRESHOLD  # noqa: E402
from mtdnetwork.mtd.completetopologyshuffle import CompleteTopologyShuffle  # noqa: E402
from mtdnetwork.mtd.ipshuffle import IPShuffle  # noqa: E402
from mtdnetwork.mtd.osdiversity import OSDiversity  # noqa: E402
from mtdnetwork.mtdai.observation import measure_features  # noqa: E402


def addresses(network):
    return [network.graph.nodes[h]["host"].ip for h in network.nodes]


def probe(seed, nodes):
    random.seed(seed)
    np.random.seed(seed)
    network = TimeNetwork(total_nodes=nodes)
    adversary = Adversary(network=network, attack_threshold=ATTACKER_THRESHOLD)
    rows = []

    def record(step, before):
        after = addresses(network)
        recorded = network.scorer.current_hosts_ip
        changed = sum(a != b for a, b in zip(before, after)) / len(after)
        value = measure_features(network, adversary, 0.0, 1)[1]["ip_variability"]
        rows.append({"seed": seed, "step": step, "hosts": len(after),
                     "recorded_list_length": None if recorded is None else len(recorded),
                     "share_of_addresses_changed": round(changed, 4), "ip_variability": round(value, 4)})

    for step, mtd in [("initial", None), ("after_ip_shuffle", IPShuffle), ("no_further_change", None),
                      ("after_topology_shuffle", CompleteTopologyShuffle), ("after_second_ip_shuffle", IPShuffle),
                      ("after_os_diversity", OSDiversity)]:
        before = addresses(network)
        if mtd is not None:
            mtd(network=network).mtd_operation(adversary)
        record(step, before)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--nodes", type=int, default=50)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "evidence" / "ip_variability_diagnostic.csv")
    args = parser.parse_args()
    rows = [r for seed in args.seeds for r in probe(seed, args.nodes)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
